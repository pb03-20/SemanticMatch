#!/usr/bin/env bash
# Start the SemanticMatch API with the project-local environment (no Docker).
#   ./run.sh                 -> http://127.0.0.1:8030  (docs at /docs)
#   PORT=8040 ./run.sh
set -euo pipefail
cd "$(dirname "$0")"
source .local/env.sh
# Use the fine-tuned models when they exist.
[ -d models/biencoder ] && export SEMANTICMATCH_ENCODER="${SEMANTICMATCH_ENCODER:-models/biencoder}"
exec uvicorn semanticmatch.api.main:app --host "${HOST:-127.0.0.1}" --port "${PORT:-8030}"
