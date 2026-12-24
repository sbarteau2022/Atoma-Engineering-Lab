#!/usr/bin/env bash
# Provenance: written in this repository, 2026-12-24, for check S1 of the om-engine-sys crate audit.
# build_shadow.sh OUT [RT_DIR] [extra compiler flags]: the shadow checker over the engine sources in RT_DIR.
# With OM_MLX_ROOT set (include/ and lib/ of MLX) the MLX executor is linked in as well: shadow --mlx.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
out="$1"
rt="${2:-$here/../../../native/rt}"
shift; [ $# -gt 0 ] && shift
src=(rt_engine rt_sha256 rt_plan_validator rt_page_pool rt_content_tag rt_snapshot_store rt_embed_pool
     rt_attention_reference rt_reference_executor rt_position)
flags=(-std=c++20 -O1 -g -Wall -Wextra -Werror -Wno-error=array-bounds -Wno-error=stringop-overflow -pthread "-I$rt" "-I$here")
link=()
if [ -n "${OM_MLX_ROOT:-}" ]; then
    src+=(rt_mlx_model_executor rt_paged_sdpa)
    flags+=(-DSHADOW_MLX -DRT_HAVE_MLX_EXECUTOR "-DRT_MLX_DEVICE_${OM_MLX_DEVICE:-CPU}" -isystem "$OM_MLX_ROOT/include" -Wno-unused-function)
    link=(-L"$OM_MLX_ROOT/lib" -lmlx "-Wl,-rpath,$(cd "$OM_MLX_ROOT/lib" && pwd)")
fi
read -r -a san <<<"${SAN--fsanitize=address,undefined -fno-sanitize-recover=all}"
objs="$(mktemp -d)"
trap 'rm -rf "$objs"' EXIT
printf '%s\n' "${src[@]}" | xargs -P 3 -I{} "${CXX:-g++}" "${flags[@]}" "${san[@]}" "$@" -c "$rt/{}.cpp" -o "$objs/{}.o"
"${CXX:-g++}" "${flags[@]}" "${san[@]}" "$@" "$here/shadow.cpp" "$objs"/*.o "${link[@]}" -o "$out"
