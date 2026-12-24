#!/usr/bin/env bash
# Install Ollama in user space and import Qwen2.5-7B-Instruct (Q4_K_M GGUF from Hugging Face). No root needed.
set -e
DIR="${OLLAMA_DIR:-$HOME/Apps/ollama}"
mkdir -p "$DIR/gguf" && cd "$DIR"
if [ ! -x bin/ollama ]; then
  curl -L -o ollama.tar.zst https://github.com/ollama/ollama/releases/download/v0.40.25/ollama-linux-amd64.tar.zst
  tar --zstd -xf ollama.tar.zst && rm ollama.tar.zst
fi
F=gguf/qwen2.5-7b-instruct-q4_k_m.gguf
[ -s "$F" ] || curl -L --retry 10 -C - -o "$F" \
  https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF/resolve/main/Qwen2.5-7B-Instruct-Q4_K_M.gguf
export OLLAMA_MODELS="$DIR/models" OLLAMA_HOST=127.0.0.1:11434
pgrep -f "ollama serve" >/dev/null || (nohup ./bin/ollama serve > serve.log 2>&1 &) ; sleep 3
printf 'FROM ./%s\nPARAMETER temperature 0\nPARAMETER num_ctx 4096\n' "$F" > Modelfile7b
./bin/ollama create qwen2.5-7b-instruct -f Modelfile7b
echo "LLM ready at http://127.0.0.1:11434/v1  (model qwen2.5-7b-instruct)"
