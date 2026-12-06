#!/usr/bin/env bash
# Convert a fine-tuned Hugging Face Whisper model into files Handy can load.
#
#   scripts/export_for_handy.sh runs/turbo-ur/best export/ urdu-turbo
#
# Produces
#   export/<name>-Q8_0.gguf, <name>-Q5_K_M.gguf   GGUF for Handy (its engine, transcribe.cpp)
#   export/ggml-<name>-q8_0.bin, -q5_0.bin        legacy GGML for whisper.cpp and older Handy
# Copy one .gguf into Handy's models folder and restart Handy; it appears under "Custom Models":
#   macOS:   ~/Library/Application Support/com.pais.handy/models/
#   Windows: %APPDATA%\com.pais.handy\models\
#   Linux:   ~/.local/share/com.pais.handy/models/
# VARIANT (default whisper-large-v3-turbo) must name the architecture: whisper-large-v3 for a large-v3 fine-tune.
# KEEP_F16=1 keeps the unquantised files too.
set -euo pipefail
MODEL_DIR=$(realpath "$1"); OUT=$(realpath -m "${2:-export}"); NAME=${3:-urdu}
VARIANT=${VARIANT:-whisper-large-v3-turbo}
TOOLS=${TOOLS_DIR:-$HOME/.cache/urdu-asr-tools}
mkdir -p "$OUT" "$TOOLS"
HERE=$(cd "$(dirname "$0")/.." && pwd)

# The versions the published files were made with.
fetch() {  # fetch <url> <dir> <commit>
  [ -d "$2" ] && return
  git clone -q "$1" "$2" && git -C "$2" checkout -q "$3"
}
fetch https://github.com/ggml-org/whisper.cpp "$TOOLS/whisper.cpp" 197887742188b0ca0368e350b6815e57a80e1375
fetch https://github.com/openai/whisper "$TOOLS/whisper" 86098128c0b4f24f0e2aa2994de830614b474227
fetch https://github.com/handy-computer/transcribe.cpp "$TOOLS/transcribe.cpp" af4ea6d44ebf23ab6b70b6d698b8bb50d2ec3982  # v0.5.2
build() {  # build <source dir> <binary that must exist> <extra cmake args...>
  local src=$1 bin=$2; shift 2
  [ -x "$src/build/bin/$bin" ] && return
  cmake -S "$src" -B "$src/build" -DCMAKE_BUILD_TYPE=Release "$@" >/dev/null
  cmake --build "$src/build" -j "$(nproc)" --config Release >/dev/null
}
build "$TOOLS/whisper.cpp" whisper-quantize -DWHISPER_BUILD_TESTS=OFF
build "$TOOLS/transcribe.cpp" transcribe-quantize -DTRANSCRIBE_BUILD_TOOLS=ON

# Both converters read vocab.json (+ added_tokens.json, merges.txt), which transformers>=5 no
# longer writes. Recreate them from the tokenizer.
STAGE=$(mktemp -d); trap 'rm -rf "$STAGE"' EXIT
cp -rL "$MODEL_DIR"/. "$STAGE"/   # -L: Hugging Face cache snapshots are symlinks into blobs/
python3 "$HERE/scripts/write_legacy_vocab.py" "$STAGE"

# --- GGUF (Handy / transcribe.cpp)
python3 "$TOOLS/transcribe.cpp/scripts/convert-whisper.py" "$STAGE" "$OUT/$NAME-F16.gguf" --variant "$VARIANT" | tail -1
for q in Q8_0 Q5_K_M; do
  "$TOOLS/transcribe.cpp/build/bin/transcribe-quantize" "$OUT/$NAME-F16.gguf" "$OUT/$NAME-$q.gguf" --quant "$q" >/dev/null
done

# --- legacy GGML (whisper.cpp)
python3 "$TOOLS/whisper.cpp/models/convert-h5-to-ggml.py" "$STAGE" "$TOOLS/whisper" "$OUT" >/dev/null
mv "$OUT/ggml-model.bin" "$OUT/ggml-$NAME.bin"
for q in q8_0 q5_0; do
  "$TOOLS/whisper.cpp/build/bin/whisper-quantize" "$OUT/ggml-$NAME.bin" "$OUT/ggml-$NAME-$q.bin" "$q" >/dev/null
done
[ -n "${KEEP_F16:-}" ] || rm -f "$OUT/$NAME-F16.gguf" "$OUT/ggml-$NAME.bin"
ls -lh "$OUT"/*"$NAME"*
