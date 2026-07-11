#!/usr/bin/env bash
# smoke_test.sh — quick sanity check against the live endpoint
# Usage: bash scripts/smoke_test.sh <endpoint_url>
#
# Example:
#   bash scripts/smoke_test.sh https://usemibibioai--say-it.modal.run

set -euo pipefail

BOLD="\033[1m"
GREEN="\033[0;32m"
RED="\033[0;31m"
RESET="\033[0m"

ENDPOINT="${1:-}"

if [ -z "$ENDPOINT" ]; then
  echo -e "${RED}Usage: bash scripts/smoke_test.sh <endpoint_url>${RESET}"
  echo "Example: bash scripts/smoke_test.sh https://usemibibioai--say-it.modal.run"
  exit 1
fi

echo -e "${BOLD}SayIt — smoke test${RESET}"
echo "Endpoint: $ENDPOINT"
echo "-------------------------------------------"

# Check: missing fields should return 400
echo -n "  Missing fields → 400 ... "
STATUS=$(curl -s -o /dev/null -w "%{http_code}" -X POST "$ENDPOINT/check")
if [ "$STATUS" = "400" ]; then
  echo -e "${GREEN}pass${RESET}"
else
  echo -e "${RED}fail (got $STATUS)${RESET}"
  exit 1
fi

# Check: oversized payload should return 413
echo -n "  Oversized audio → 413 ... "
BIG_FILE=$(dd if=/dev/zero bs=1M count=16 2>/dev/null | head -c 16777216)
STATUS=$(echo "$BIG_FILE" | curl -s -o /dev/null -w "%{http_code}" \
  -X POST "$ENDPOINT/check" \
  -F "expected_text=test" \
  -F "audio=@-;type=audio/wav")
if [ "$STATUS" = "413" ]; then
  echo -e "${GREEN}pass${RESET}"
else
  echo -e "${RED}fail (got $STATUS)${RESET}"
  exit 1
fi

echo ""
echo -e "${GREEN}${BOLD}Smoke test passed.${RESET}"
echo ""
echo "For a full pronunciation check test, use a real audio file:"
echo "  curl -X POST $ENDPOINT/check \\"
echo "    -F 'audio=@your_audio.webm' \\"
echo "    -F 'expected_text=ekamba esio mfon'"
