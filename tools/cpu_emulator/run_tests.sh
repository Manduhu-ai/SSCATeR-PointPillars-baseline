#!/bin/sh
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
"$HERE/build_emulated.sh" > /dev/null || exit 1
BIN="$HERE/build/cuda_pp_emu"
TMP=${TMPDIR:-/tmp}/cuda_pp_emu_tests
fail=0
run() {
    name=$1; shift
    rm -rf "$TMP/$name"; mkdir -p "$TMP/$name"
    "$BIN" --small --print-every 0 --dump "$TMP/$name" "$@" > "$TMP/$name.log" 2>&1 || { echo "$name: CRASH"; fail=1; return; }
    res=$(python3 "$ROOT/tools/check_reference.py" "$TMP/$name" | tail -2 | tr '\n' ' ')
    echo "$name ($*): $res"
    echo "$res" | grep -q PASS || fail=1
}
run default         --frames 40
run no_refresh_long --frames 150 --refresh 0 --dump-every 10
run topk_overflow   --frames 30 --pre-max 32 --post-max 16
run per_class_nms   --frames 30 --per-class-nms --nms 0.01
run openpcdet_up    --frames 30 --deconv-kernel 1 2 4 --deconv-pad 0 0 0
run tf_same_pad     --frames 30 --conv-pad 0 --deconv-pad 0 0 0
run user_head       --frames 20 --anchors 21 --classes 1 --channels 24 --pfn-channels 32
run no_padding_seed --frames 30 --seed 7 --score 0.1
exit $fail
