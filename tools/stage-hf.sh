#!/usr/bin/env bash
# Assembles one folder per Hugging Face model repo in build/hf/<repo>/, ready for `hf upload`:
#   README.md (the model card, voices/<voice>/hf/README.md), LICENSE, onnx/ (model files), export/ (scripts)
# Model files come from the local, git-ignored model folders (voices/<voice>/web/model or voices/<voice>/model),
# copied with APFS clones where possible (no extra disk space).
#   tools/stage-hf.sh               all voices
#   tools/stage-hf.sh kareem nabra  some
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
OUT=build/hf

repo_of() {
  case "$1" in
    bayan) echo Bayan-Arabic-TTS-v1.0-ONNX ;;
    nabra) echo Nabra-82M-ONNX ;;
    kareem) echo piper-ar_JO-kareem-medium-ONNX ;;
    nipponjo) echo tts-arabic-nipponjo-ONNX ;;
    *) echo "unknown voice $1" >&2; exit 1 ;;
  esac
}
model_dir_of() { [ "$1" = nipponjo ] && echo voices/nipponjo/model || echo "voices/$1/web/model"; }
files_of() {
  case "$1" in
    bayan) (cd "$(model_dir_of bayan)" && ls bayan_config.json voice_ctx.bin bos_emb.bin {text_encoder,decoder_step,lt_sample}{,_fp16,_fp16gpu}.onnx codec_decoder.onnx) ;;
    nabra) echo nabra_config.json voice_af_msa.bin nabra.onnx nabra_fp16.onnx ;;
    kareem) echo kareem_config.json kareem.onnx kareem_fp16.onnx tashkeel ;;
    nipponjo) echo nipponjo_config.json mixer128_dur.onnx vocos22.onnx mixer128_dur_fp16.onnx vocos22_fp16.onnx ;;
  esac
}
copy() { cp -cRL "$1" "$2" 2>/dev/null || cp -RL "$1" "$2"; }

licence() {
  local v=$1 dir=$2
  case "$v" in
    nabra) cp LICENSE "$dir/LICENSE" ;;
    nipponjo) cp LICENSES/CC-BY-NC-4.0.txt "$dir/LICENSE" ;;
    kareem) cat > "$dir/LICENSE.md" <<'MD'
# Licence

- The voice (`onnx/kareem*.onnx`, `onnx/kareem_config.json`) is Piper's `ar_JO-kareem-medium` from
  https://huggingface.co/rhasspy/piper-voices, published under the MIT licence. The training data's licence is not
  stated (https://github.com/AliMokhammad/arabicttstrain/).
- The diacritizer (`onnx/tashkeel/`) is libtashkeel (https://github.com/mush42/libtashkeel), MIT.
- The scripts in `export/` are Nutuq's, Apache-2.0 (https://github.com/KhaledElAnsari/nutuq/blob/main/LICENSE).
MD
    ;;
    bayan) cat > "$dir/LICENSE.md" <<'MD'
# Licence

The model files in `onnx/` are converted from anwar-dev/Bayan-Arabic-TTS-v1.0, based on NVIDIA's MagpieTTS.
Licensed by NVIDIA Corporation under the NVIDIA Open Model License:
https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/

The scripts in `export/` are Nutuq's, Apache-2.0 (https://github.com/KhaledElAnsari/nutuq/blob/main/LICENSE).
MD
    ;;
  esac
}

voices=("$@")
[ ${#voices[@]} -eq 0 ] && voices=(bayan nabra kareem nipponjo)
for v in "${voices[@]}"; do
  repo=$(repo_of "$v")
  src=$(model_dir_of "$v")
  dir="$OUT/$repo"
  rm -rf "$dir" && mkdir -p "$dir/onnx" "$dir/export"
  cp "voices/$v/hf/README.md" "$dir/README.md"
  licence "$v" "$dir"
  for f in $(files_of "$v"); do
    [ -e "$src/$f" ] || { echo "missing $src/$f (run the export first)" >&2; exit 1; }
    copy "$src/$f" "$dir/onnx/"
  done
  for f in voices/$v/export/*; do case "$f" in *.pyc|*/__pycache__) ;; *) copy "$f" "$dir/export/" ;; esac; done
  echo "$(du -sh "$dir" | cut -f1)  $dir  ->  nutuq-tts/$repo"
done
