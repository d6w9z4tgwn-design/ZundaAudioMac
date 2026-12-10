#!/bin/zsh
set -eu
cd -- "${0:A:h}/.."
export PATH="/opt/homebrew/bin:$HOME/.local/bin:$PATH"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1
export TQDM_DISABLE=1

applio="${1:-../voice-character/Applio}"
if (( $# )); then shift; fi
uv sync --locked --extra prepare --extra duet
mkdir -p models vendor
revision=eec7791a59eb09d0f56f1189df55e9852848e692
if [[ ! -d vendor/rvc-mlx/.git ]]; then
    git init -q vendor/rvc-mlx
    git -C vendor/rvc-mlx remote add origin https://github.com/Acelogic/Retrieval-based-Voice-Conversion-MLX.git
    git -C vendor/rvc-mlx fetch --depth 1 origin "$revision"
    git -C vendor/rvc-mlx checkout --detach FETCH_HEAD
fi
if [[ "$(git -C vendor/rvc-mlx rev-parse HEAD)" != "$revision" ]]; then
    print -u2 "vendor/rvc-mlx が想定したコミットと一致しません"
    exit 1
fi
patches=(rvc-mlx.patch rvc-fricatives.patch rvc-synthesis.patch)
if git -C vendor/rvc-mlx apply --reverse --check "$PWD/scripts/rvc-synthesis.patch" 2>/dev/null; then
    # The synthesis patch changes context used by the base patch's reverse check.
    patches=(rvc-fricatives.patch)
fi
patches+=(rvc-relative-attention.patch rvc-feature-transfer.patch rvc-compiled-decoder.patch)
for patch in "${patches[@]}"; do
    if [[ "$patch" == rvc-fricatives.patch ]] &&
        git -C vendor/rvc-mlx apply --reverse --check "$PWD/scripts/rvc-feature-transfer.patch" 2>/dev/null; then
        # The feature-transfer patch rewrites the fricative-protection hunk.
        continue
    fi
    patch_file="$PWD/scripts/$patch"
    if git -C vendor/rvc-mlx apply --check "$patch_file" 2>/dev/null; then
        git -C vendor/rvc-mlx apply "$patch_file"
    else
        git -C vendor/rvc-mlx apply --reverse --check "$patch_file"
    fi
done
if [[ $# -gt 0 || ! -s models/zundamon.npz || ! -s models/zundamon.json || ! -s models/zundamon.index ||
      ! -s vendor/rvc-mlx/rvc/models/embedders/contentvec/hubert_mlx.npz ||
      ! -s vendor/rvc-mlx/rvc_mlx/models/predictors/rmvpe_mlx.npz ]]; then
    .venv/bin/python scripts/prepare_rvc.py "$applio" "$@"
fi
.venv/bin/python scripts/prepare_roformer.py config/quality.toml --seed "$(dirname -- "$applio")/model-cache/bs-roformer"

duet=models/medleyvox-duet.pth
checksum=5c8ff43108ee58ffc9555359fa05727534d4448d95d58b563332026487de43c8
if [[ ! -s "$duet" ]]; then
    temp=$(mktemp models/.duet.XXXXXX)
    trap 'rm -f -- "$temp"' EXIT
    curl --fail --location --retry 2 --silent --show-error \
        https://huggingface.co/Cyru5/MedleyVox/resolve/5c9e4e0d909e5a006c992b3422901ed416f4e57f/multi_singing_librispeech/vocals.pth \
        --output "$temp"
    print "$checksum  $temp" | shasum -a 256 -c -
    mv -- "$temp" "$duet"
    trap - EXIT
else
    print "$checksum  $duet" | shasum -a 256 -c -
fi
.venv/bin/python -m zundaaudiomac.cli doctor
