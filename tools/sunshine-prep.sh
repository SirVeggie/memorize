#!/bin/sh
# Sunshine's global prep command: when a stream starts, have Memorize free VRAM for the encoder (unloading models if
# it must); when it ends, lift the reserve. Usage: sunshine-prep.sh GB (0 lifts it). The key (admin models: all) is
# $MEMORIZE_KEY, else the one in state/sunshine.key. Always exits 0: a failure here must not stop the stream from starting.
key=${MEMORIZE_KEY:-$(cat "$(dirname "$0")/../state/sunshine.key" 2>/dev/null)}
curl -s -m 30 -o /dev/null -H "Authorization: Bearer $key" -H "Content-Type: application/json" \
    -d "{\"gb\": ${1:-1.5}}" http://127.0.0.1:6366/admin/vram/reserve
exit 0
