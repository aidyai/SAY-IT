<div align="center">
  <img src="assets/sayit.png" alt="A learner using Etimbuk to practice Ibibio pronunciation, with SayIt feedback shown on screen" width="100%" style="border-radius: 12px;" />
</div>

<br />

<div align="center">
  <h1>SayIt</h1>
  <p><strong>Real-time pronunciation engine for Efik and Ibibio.</strong><br />
  The ASR backbone of <a href="https://usemibibioai.com">Etimbuk</a> by Usem AI.</p>
</div>

---

## The problem

Google, Azure, and AWS have speech recognition for dozens of languages. Efik and Ibibio — the 4th most spoken language group in Nigeria, with over 15 million speakers across West Africa, the UK, the US, and Canada — are not among them. There is no off-the-shelf solution. There is no fallback.

Etimbuk is a language learning platform built to keep Efik and Ibibio alive for the next generation of speakers. For it to work, learners need to hear a word, say it, and know immediately whether they got it right. That feedback loop is SayIt.

---

## What it does

A learner inside Etimbuk sees a phrase on screen. They tap the microphone and speak. SayIt:

- Accepts audio in any format the browser produces (WebM, MP4, OGG, WAV)
- Converts it to 16 kHz mono and runs it through a TensorRT-LLM–accelerated Whisper model
- Scores the result character-by-character against the expected phrase
- Returns word-level feedback — each word marked correct or incorrect, with what was actually heard

All of this happens in under a second, for up to 300 learners at once.

---

## How it's built

Everything is in `say_it.py` — one file, deployed to Modal.

```
Browser (Etimbuk)
      │
      ▼
  api()                     lightweight router, no GPU
  · validates input          fails fast with clean 4xx errors
  · assigns request ID       for session tracking in Etimbuk
      │
      ▼
  SayIt                     A100-80GB · TRT-LLM Whisper
  · 20 containers            320 parallel slots total
  · single drain loop        no race conditions under concurrent load
  · 300s warm window         stays hot between learner sessions
  · 120s hard timeout        never hangs, always returns
```

The scoring algorithm is character-level, not word-level. This matters for Efik and Ibibio because ASR models trained on limited data sometimes merge or split words differently than written form. Character-level matching absorbs that without penalizing the learner for a spacing artifact.

---

## API

**`POST /check`** — `multipart/form-data`

| Field | Required | Description |
|---|---|---|
| `audio` | yes | Any browser audio format · max 15 MB |
| `expected_text` | yes | The phrase the learner was supposed to say |
| `request_id` | no | Optional — echoed back for session correlation |

**Response**

```json
{
  "score": 0.87,
  "transcript": "ekamba esio mbon",
  "expected": "ekamba esio mfon",
  "words": [
    { "word": "ekamba", "heard": "ekamba", "correct": true  },
    { "word": "esio",   "heard": "esio",   "correct": true  },
    { "word": "mfon",   "heard": "mbon",   "correct": false }
  ],
  "requestId": "abc-123"
}
```

Every error returns the same shape — no raw tracebacks, no leaked internals:

```json
{
  "error": true,
  "code": "ASR_TIMEOUT",
  "message": "Speech recognition timed out. Please try again.",
  "retryable": true,
  "requestId": "abc-123"
}
```

Error codes: `ASR_TIMEOUT` · `AUDIO_ERROR` · `ENGINE_ERROR` · `AUDIO_TOO_LARGE` · `MISSING_FIELD` · `GATEWAY_ERROR`

---

## Deploy

```bash
# Deploy to Modal
bash scripts/deploy.sh

# Verify the live endpoint
bash scripts/smoke_test.sh <your-modal-endpoint>
```

Requires a Modal account, a `huggingface-secret` Modal secret, and a `whisper-trtllm-vol` volume with pre-built Whisper TRT-LLM engine weights.

Copy `.env.example` to `.env` and fill in your `HF_TOKEN` before running.

---

## Repo structure

```
say-it/
├── say_it.py                  ← the engine — one file, the whole product
├── scripts/
│   ├── deploy.sh              ← validates prereqs and deploys to Modal
│   └── smoke_test.sh          ← hits the live endpoint, checks error responses
├── .github/
│   └── workflows/
│       └── ci.yml             ← lint on PR · auto-deploy on merge to main
├── .env.example
├── .gitignore
├── pyproject.toml
└── README.md
```

---

<div align="center">
  <p>Built by <strong><a href="https://usemibibioai.com">Usem AI</a></strong><br />
  Building language technology for the languages that matter to the people who speak them.</p>
</div>
