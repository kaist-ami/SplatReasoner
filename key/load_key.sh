#!/usr/bin/env bash

KEY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KEY_FILE="${SPLATREASONER_KEY_FILE:-${KEY_DIR}/openai_api_key.txt}"

if [[ ! -s "${KEY_FILE}" ]]; then
  echo "Missing OpenAI key file: ${KEY_FILE}" >&2
  return 1 2>/dev/null || exit 1
fi

export OPENAI_API_KEY
OPENAI_API_KEY="$(tr -d '\r\n' < "${KEY_FILE}")"
