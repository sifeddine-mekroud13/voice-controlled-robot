#!/usr/bin/env bash
# Download the faster-whisper "small" model (~480 MB) into models/whisper-small.
set -e
cd "$(dirname "$0")/.."
mkdir -p models/whisper-small
for f in config.json tokenizer.json vocabulary.txt model.bin; do
  [ -s models/whisper-small/$f ] || curl -L --retry 5 -o models/whisper-small/$f \
    https://huggingface.co/Systran/faster-whisper-small/resolve/main/$f
done
echo "models/whisper-small ready"
