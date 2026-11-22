#!/bin/sh
# Sunshine's global prep command: when a stream starts, reserve VRAM for its encoder (Memorize unloads models if it
# must); when it ends, lift the reservation. Usage: sunshine-prep.sh [INITIAL_GB [HEADROOM_GB]] (default 0.75 and 0.2;
# 0 lifts it). The key (admin vram: max) is $MEMORIZE_KEY, else the one in state/sunshine.key. Always exits 0: a failure
# here must not stop the stream from starting.
#
# The reservation is dynamic: Sunshine's own VRAM (measured by its process name) plus the headroom, and at least
# INITIAL_GB in all while the stream starts and its encoder grows. It ends if Sunshine exits. Release (from the web UI)
# just drops it; Kill restarts Sunshine (sunshine-restart.sh), which ends the stream and frees the encoder's VRAM but
# leaves Sunshine there to reconnect to.
key=${MEMORIZE_KEY:-$(cat "$(dirname "$0")/../state/sunshine.key" 2>/dev/null)}
# A 4K 60 Hz stream took Sunshine from 0.26 to 0.48 GB, and held there (2026-11-23).
initial=${1:-0.75}
headroom=${2:-0.2}
pid=$(pgrep -xo sunshine)
restart="$(cd "$(dirname "$0")" && pwd)/sunshine-restart.sh"
if [ "$initial" = 0 ] || [ -z "$pid" ]; then
    body="{\"name\": \"sunshine\", \"gb\": 0}"
else
    body="{\"name\": \"sunshine\", \"priority\": \"max\", \"pid\": $pid, \"usage\": {\"process\": \"sunshine\"},
           \"dynamic\": {\"initial_gb\": $initial, \"headroom_gb\": $headroom},
           \"release\": {\"drop\": true}, \"kill\": {\"command\": [\"$restart\"]}, \"grace_s\": 5}"
fi
curl -s -m 30 -o /dev/null -H "Authorization: Bearer $key" -H "Content-Type: application/json" -d "$body" \
    http://127.0.0.1:6366/admin/vram/reserve
exit 0
