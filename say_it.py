"""
say_it.py — SayIt pronunciation-check API
==========================================
The pronunciation engine behind Etimbuk by Usem AI.
Real-time speech scoring for Efik and Ibibio.

Fixes applied (in priority order):
  1. scaledown_window raised to 300s — eliminates cold-start pain for normal use
  2. Shared-executor race condition fixed — thread-safe result routing via asyncio
  3. Overall ASR timeout — no infinite hang if a response is lost
  4. Explicit concurrency — @modal.concurrent on both SayIt and api()
  5. Lightweight api() image — front door no longer pays GPU-image cold-start cost
  6. Input validation — clean 4xx on missing/oversized fields before any work starts
  7. Structured error handling everywhere — no raw internals leak to clients
  8. Horizontal scaling via max_containers — absorb 300 concurrent by spinning workers
  9. Request IDs — every response echoes a requestId for logging / session tracking
"""

from __future__ import annotations

import asyncio
import os
import re
import subprocess
import tempfile
import time
import uuid
from difflib import SequenceMatcher

import modal

# ---------------------------------------------------------------------------
# SHARED CONSTANTS
# ---------------------------------------------------------------------------
CUDA_VERSION   = "12.4.1"
TORCH_VERSION  = "2.4.0"
TRTLLM_VERSION = "0.13.0"
PYTHON_VERSION = "3.10"

HF_MODEL_DIR = "/weights/whisper-hf"
ENGINE_DIR   = "/weights/whisper-engine"

SCALEDOWN_WINDOW = 300        # 5 min warm window — covers any learner pause
MAX_AUDIO_BYTES  = 15 * 1024 * 1024  # 15 MB ceiling on uploads
ASR_TOTAL_TIMEOUT = 120       # hard timeout per request — never hangs

# ---------------------------------------------------------------------------
# TWO IMAGES
#   gpu_image  — heavyweight, only loaded by SayIt workers
#   web_image  — featherweight, loaded by the api() router
# ---------------------------------------------------------------------------
gpu_image = (
    modal.Image.from_registry(
        f"nvidia/cuda:{CUDA_VERSION}-devel-ubuntu22.04",
        add_python=PYTHON_VERSION,
    )
    .apt_install(
        "git", "wget", "ffmpeg", "cmake",
        "openmpi-bin", "libopenmpi-dev", "libsndfile1",
    )
    .pip_install(
        f"torch=={TORCH_VERSION}+cu124",
        extra_options="--extra-index-url https://download.pytorch.org/whl/cu124",
    )
    .pip_install(
        f"tensorrt-llm=={TRTLLM_VERSION}",
        "pynvml<12",
        "cuda-python==12.4.0",
        extra_options=(
            "--extra-index-url https://pypi.nvidia.com "
            "--extra-index-url https://download.pytorch.org/whl/cu124"
        ),
    )
    .pip_install(
        "transformers>=4.45.0",
        "huggingface_hub[hf_transfer]",
        "hf_transfer",
        "soundfile",
        "librosa",
        "numpy>=1.26.0",
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
)

web_image = (
    modal.Image.debian_slim(python_version=PYTHON_VERSION)
    .pip_install("starlette", "uvicorn[standard]", "python-multipart")
)

volume    = modal.Volume.from_name("whisper-trtllm-vol")
hf_secret = modal.Secret.from_name("huggingface-secret")

app = modal.App(name="say-it")


# ---------------------------------------------------------------------------
# INFERENCE CLASS
# ---------------------------------------------------------------------------
@app.cls(
    image=gpu_image,
    gpu="A100-80GB",
    scaledown_window=SCALEDOWN_WINDOW,
    volumes={"/weights": volume},
    secrets=[hf_secret],
    max_containers=20,
)
@modal.concurrent(max_inputs=16)
class SayIt:

    @modal.enter()
    def load(self):
        import tensorrt_llm.bindings.executor as trtllm
        from transformers import WhisperProcessor, AutoTokenizer

        self.processor = WhisperProcessor.from_pretrained(HF_MODEL_DIR)
        self.tok       = AutoTokenizer.from_pretrained(HF_MODEL_DIR)

        self.sot_id        = self.tok.convert_tokens_to_ids("<|startoftranscript|>")
        self.transcribe_id = self.tok.convert_tokens_to_ids("<|transcribe|>")
        self.no_ts_id      = self.tok.convert_tokens_to_ids("<|notimestamps|>")
        self.eos_id        = self.tok.eos_token_id
        self.pad_id        = self.tok.pad_token_id or self.tok.eos_token_id

        self.executor = trtllm.Executor(
            encoder_model_path=f"{ENGINE_DIR}/encoder",
            decoder_model_path=f"{ENGINE_DIR}/decoder",
            model_type=trtllm.ModelType.ENCODER_DECODER,
            executor_config=trtllm.ExecutorConfig(1, max_batch_size=16),
        )

        # Container-level shared state — fixes the concurrent race condition.
        # _drain_loop() is the only place await_responses() is ever called.
        # Each _asr() call registers its own asyncio.Event and waits on it.
        self._shared_results: dict[int, list[int]] = {}
        self._pending:        dict[int, asyncio.Event] = {}
        self._lock = asyncio.Lock()

        asyncio.get_event_loop().create_task(self._drain_loop())

    async def _drain_loop(self):
        """Single consumer of TRT-LLM responses — routes each to its waiting caller."""
        import datetime

        while True:
            try:
                responses = self.executor.await_responses(
                    datetime.timedelta(milliseconds=50)
                )
                async with self._lock:
                    for resp in responses:
                        rid = resp.request_id
                        self._shared_results[rid] = (
                            None if resp.has_error()
                            else resp.result.output_token_ids[0]
                        )
                        ev = self._pending.get(rid)
                        if ev:
                            ev.set()
            except Exception:
                pass  # drain loop must never die

            await asyncio.sleep(0.02)

    def _mel(self, audio_array):
        import torch
        feats = self.processor.feature_extractor(
            audio_array, sampling_rate=16000, return_tensors="pt"
        ).input_features
        return feats.squeeze(0).permute(1, 0).to(torch.float16).contiguous().cpu()

    def _convert_to_wav(self, audio_bytes: bytes) -> str:
        """Convert any browser audio format to 16 kHz mono WAV."""
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmp_path = tmp.name
        tmp.close()

        result = subprocess.run(
            ["ffmpeg", "-y", "-i", "pipe:0", "-ar", "16000", "-ac", "1", "-f", "wav", tmp_path],
            input=audio_bytes,
            capture_output=True,
        )

        if result.returncode != 0:
            os.unlink(tmp_path)
            raise RuntimeError(f"audio_conversion_failed: {result.stderr.decode()[-300:]}")

        return tmp_path

    async def _asr(self, audio_bytes: bytes) -> str:
        import librosa
        import tensorrt_llm.bindings.executor as trtllm

        tmp_path = self._convert_to_wav(audio_bytes)
        try:
            y, _ = librosa.load(tmp_path, sr=16000)
        finally:
            os.unlink(tmp_path)

        chunk_len = 30 * 16000
        chunks = [y[i:i + chunk_len] for i in range(0, len(y), chunk_len)]
        sots   = [self.sot_id, self.transcribe_id, self.no_ts_id]

        rids   = []
        events = {}
        async with self._lock:
            for feat in [self._mel(c) for c in chunks]:
                req = trtllm.Request(
                    input_token_ids=sots,
                    max_tokens=448,
                    encoder_input_features=feat,
                    encoder_output_length=1500,
                    end_id=self.eos_id,
                    pad_id=self.pad_id,
                    sampling_config=trtllm.SamplingConfig(beam_width=1),
                )
                rid = self.executor.enqueue_request(req)
                rids.append(rid)
                ev = asyncio.Event()
                self._pending[rid] = ev
                events[rid] = ev

        deadline = time.monotonic() + ASR_TOTAL_TIMEOUT
        for rid in rids:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("asr_timeout")
            try:
                await asyncio.wait_for(events[rid].wait(), timeout=remaining)
            except asyncio.TimeoutError:
                raise TimeoutError("asr_timeout")

        parts = []
        async with self._lock:
            for rid in rids:
                self._pending.pop(rid, None)
                tokens = self._shared_results.pop(rid, None)
                if tokens is None:
                    raise RuntimeError("asr_engine_error")
                parts.append(self.tok.decode(tokens, skip_special_tokens=True).strip())

        return " ".join(parts).strip()

    @staticmethod
    def _normalize(text: str) -> str:
        text = text.lower().strip()
        text = re.sub(r"[^\w\s]", "", text)
        text = re.sub(r"\s+", " ", text)
        return text

    @staticmethod
    def _score(expected: str, got: str) -> dict:
        e_words = SayIt._normalize(expected).split()
        g_words = SayIt._normalize(got).split()

        e_str = "".join(e_words)
        g_str = "".join(g_words)
        ratio = SequenceMatcher(None, e_str, g_str, autojunk=False).ratio()

        wm    = SequenceMatcher(None, e_words, g_words, autojunk=False)
        words = []
        for tag, i1, i2, j1, j2 in wm.get_opcodes():
            if tag == "equal":
                for w in e_words[i1:i2]:
                    words.append({"word": w, "heard": w, "correct": True})
            elif tag == "replace":
                e_chunk = e_words[i1:i2]
                g_chunk = g_words[j1:j2]
                correct_chunk = "".join(e_chunk) == "".join(g_chunk)
                for idx, ew in enumerate(e_chunk):
                    gw = g_chunk[idx] if idx < len(g_chunk) else ""
                    words.append({"word": ew, "heard": ew if correct_chunk else gw, "correct": correct_chunk})
            elif tag == "delete":
                for ew in e_words[i1:i2]:
                    words.append({"word": ew, "heard": "", "correct": False})

        return {
            "score":      round(ratio, 2),
            "words":      words,
            "transcript": got,
            "expected":   expected,
        }

    @modal.method()
    async def check(self, audio_bytes: bytes, expected_text: str, request_id: str) -> dict:
        try:
            transcript = await self._asr(audio_bytes)
            result     = self._score(expected_text, transcript)
            result["requestId"] = request_id
            return result

        except TimeoutError:
            return {"error": True, "code": "ASR_TIMEOUT",
                    "message": "Speech recognition timed out. Please try again.",
                    "retryable": True, "requestId": request_id}
        except RuntimeError as exc:
            is_audio = str(exc).startswith("audio_conversion_failed")
            return {"error": True,
                    "code": "AUDIO_ERROR" if is_audio else "ENGINE_ERROR",
                    "message": ("Could not read the audio. Please check the format and try again."
                                if is_audio else "Speech engine error. Please try again."),
                    "retryable": not is_audio, "requestId": request_id}
        except Exception:
            return {"error": True, "code": "INTERNAL_ERROR",
                    "message": "An unexpected error occurred. Please try again.",
                    "retryable": True, "requestId": request_id}


# ---------------------------------------------------------------------------
# API ROUTER — lightweight, no GPU
# ---------------------------------------------------------------------------
@app.function(
    image=web_image,
    scaledown_window=SCALEDOWN_WINDOW,
    max_containers=5,
)
@modal.concurrent(max_inputs=200)
@modal.asgi_app(label="say-it")
def api():
    from starlette.applications import Starlette
    from starlette.routing    import Route
    from starlette.requests   import Request
    from starlette.responses  import JSONResponse

    say_it = SayIt()

    async def check(request: Request):
        content_type = request.headers.get("content-type", "")
        if "multipart/form-data" not in content_type:
            return JSONResponse({"error": True, "code": "BAD_REQUEST",
                                 "message": "Request must be multipart/form-data."}, status_code=400)

        form = await request.form()

        if "expected_text" not in form:
            return JSONResponse({"error": True, "code": "MISSING_FIELD",
                                 "message": "Missing required field: expected_text"}, status_code=400)
        expected_text = str(form["expected_text"]).strip()
        if not expected_text:
            return JSONResponse({"error": True, "code": "INVALID_FIELD",
                                 "message": "expected_text must not be empty."}, status_code=400)

        if "audio" not in form:
            return JSONResponse({"error": True, "code": "MISSING_FIELD",
                                 "message": "Missing required field: audio"}, status_code=400)
        audio_bytes = await form["audio"].read()
        if len(audio_bytes) == 0:
            return JSONResponse({"error": True, "code": "INVALID_FIELD",
                                 "message": "audio file is empty."}, status_code=400)
        if len(audio_bytes) > MAX_AUDIO_BYTES:
            return JSONResponse({"error": True, "code": "AUDIO_TOO_LARGE",
                                 "message": f"Audio exceeds the {MAX_AUDIO_BYTES // (1024*1024)} MB limit."},
                                status_code=413)

        request_id = (
            request.headers.get("x-request-id")
            or str(form.get("request_id", ""))
            or str(uuid.uuid4())
        )

        try:
            result = await say_it.check.remote.aio(audio_bytes, expected_text, request_id)
            return JSONResponse(result, status_code=200 if not result.get("error") else 500)
        except Exception:
            return JSONResponse({"error": True, "code": "GATEWAY_ERROR",
                                 "message": "Failed to reach the ASR worker. Please try again.",
                                 "retryable": True, "requestId": request_id}, status_code=503)

    return Starlette(routes=[Route("/check", check, methods=["POST"])])


