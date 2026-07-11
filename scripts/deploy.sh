#!/usr/bin/env bash
# deploy.sh — deploy SayIt to Modal
# Usage: bash scripts/deploy.sh [--env staging|production]

set -euo pipefail

ENV="${2:-production}"
BOLD="\033[1m"
GREEN="\033[0;32m"
YELLOW="\033[0;33m"
RED="\033[0;31m"
RESET="\033[0m"

echo -e "${BOLD}SayIt — deploying to ${ENV}${RESET}"
echo "-------------------------------------------"

# 1. Check modal is installed
if ! command -v modal &> /dev/null; then
  echo -e "${RED}Error: modal CLI not found.${RESET}"
  echo "Install it with: pip install modal"
  exit 1
fi

# 2. Check modal is authenticated
if ! modal token show &> /dev/null; then
  echo -e "${RED}Error: not authenticated with Modal.${RESET}"
  echo "Run: modal token new"
  exit 1
fi

# 3. Check the volume exists
echo -e "${YELLOW}Checking whisper-trtllm-vol volume...${RESET}"
if ! modal volume list 2>/dev/null | grep -q "whisper-trtllm-vol"; then
  echo -e "${RED}Error: Modal volume 'whisper-trtllm-vol' not found.${RESET}"
  echo "This volume must contain the pre-built Whisper TRT-LLM engine weights."
  echo "See README.md for setup instructions."
  exit 1
fi

# 4. Check the secret exists
echo -e "${YELLOW}Checking huggingface-secret...${RESET}"
if ! modal secret list 2>/dev/null | grep -q "huggingface-secret"; then
  echo -e "${RED}Error: Modal secret 'huggingface-secret' not found.${RESET}"
  echo "Create it with: modal secret create huggingface-secret HF_TOKEN=your_token_here"
  exit 1
fi

# 5. Deploy
echo -e "${YELLOW}Deploying say_it.py...${RESET}"
modal deploy say_it.py

echo ""
echo -e "${GREEN}${BOLD}Deployed successfully.${RESET}"
echo ""
echo "Your endpoint:"
modal app list 2>/dev/null | grep "say-it" || echo "  Run 'modal app list' to see the endpoint URL."
echo ""
echo "Test it:"
echo "  bash scripts/smoke_test.sh"
