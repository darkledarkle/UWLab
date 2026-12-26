# Source in a dedicated DINO benchmark process before importing torch.
# Usage: source fastpath/src/dino/cache_recipe.sh PRIVATE_DIR [triton]
if [[ $# -lt 1 || $# -gt 2 || -z "$1" || ( $# == 2 && "$2" != triton ) ]]; then
    echo 'source cache_recipe.sh PRIVATE_DIR [triton]' >&2
    return 2
fi
mkdir -p "$1" || return 1
export TORCHINDUCTOR_CACHE_DIR
TORCHINDUCTOR_CACHE_DIR=$(cd "$1" && pwd -P) || return 1
export TRITON_HOME="$TORCHINDUCTOR_CACHE_DIR/triton-home"
if [[ ${2:-} == triton ]]; then
    export TORCHINDUCTOR_MAX_AUTOTUNE_CONV_BACKENDS=TRITON
    export TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_BACKENDS=TRITON
fi
