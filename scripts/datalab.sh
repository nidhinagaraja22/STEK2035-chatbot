#!/bin/bash
# Starts the chatbot on the Data Lab:
#   bash scripts/datalab.sh               (qwen2.5:32b)
#   bash scripts/datalab.sh gemma3:27b
# Only ~/vault survives a server restart there, so everything is stored in it.
set -e
cd "$(dirname "$0")/.."
MODEL=${1:-qwen2.5:32b}
export OLLAMA_MODELS=${OLLAMA_MODELS:-$HOME/vault/ollama/models}
export HF_HOME=${HF_HOME:-$HOME/vault/huggingface}
export PATH="$PATH:$HOME/vault/ollama/bin"

[ -d .venv ] || python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install -q -r backend/requirements.txt
python3 -m pip install -q anywidget  # for chatbot.ipynb, which runs in Jupyter's own Python

if ! command -v ollama > /dev/null; then
    echo "Installing Ollama in ~/vault/ollama"
    mkdir -p ~/vault/ollama
    .venv/bin/python -m pip install -q zstandard
    curl -fL -# https://github.com/ollama/ollama/releases/latest/download/ollama-linux-amd64.tar.zst -o ~/vault/ollama.tar.zst
    .venv/bin/python - <<'PY'
import tarfile
from pathlib import Path
import zstandard
vault = Path.home() / "vault"
with open(vault / "ollama.tar.zst", "rb") as f:
    with tarfile.open(fileobj=zstandard.ZstdDecompressor().stream_reader(f), mode="r|") as archive:
        archive.extractall(vault / "ollama")
PY
    rm ~/vault/ollama.tar.zst
fi

if ! curl -s localhost:11434 > /dev/null; then
    nohup ollama serve > ollama.log 2>&1 &
    for _ in $(seq 30); do curl -s localhost:11434 > /dev/null && break; sleep 1; done
    curl -s localhost:11434 > /dev/null || { tail ollama.log; exit 1; }
fi
ollama pull "$MODEL"
ollama run "$MODEL" "" > /dev/null  # loads it, so the first question doesn't time out

echo "Reload this browser tab once, then open chatbot.ipynb and run the cell. The address below only works on the server."
OLLAMA_MODEL=$MODEL .venv/bin/python -m uvicorn backend.rag_server:app --port 8000
