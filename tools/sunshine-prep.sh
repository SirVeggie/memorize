#!/bin/sh
# Sunshine's global prep command: when a stream starts, reserve VRAM for its encoder (Memorize unloads models if it
# must); when it ends, lift the reservation. Usage: sunshine-prep.sh GB (0 lifts it). The key (admin vram: max) is
# $MEMORIZE_KEY, else the one in state/sunshine.key. Always exits 0: a failure here must not stop the stream from starting.
#
# The reservation follows Sunshine's process: what its encoder takes comes out of the room, and it ends if Sunshine
# exits. Release (from the web UI) just drops the reservation; Kill restarts Sunshine (sunshine-restart.sh), which
# ends the stream and frees the encoder's VRAM but leaves Sunshine there to reconnect to.
key=${MEMORIZE_KEY:-$(cat "$(dirname "$0")/../state/sunshine.key" 2>/dev/null)}
gb=${1:-1.5}
pid=$(pgrep -xo sunshine)
restart="$(cd "$(dirname "$0")" && pwd)/sunshine-restart.sh"
if [ "$gb" = 0 ] || [ -z "$pid" ]; then
    body="{\"name\": \"sunshine\", \"gb\": 0}"
else
    body="{\"name\": \"sunshine\", \"gb\": $gb, \"priority\": \"max\", \"pid\": $pid,
           \"release\": {\"drop\": true}, \"kill\": {\"command\": [\"$restart\"]}, \"grace_s\": 5}"
fi
curl -s -m 30 -o /dev/null -H "Authorization: Bearer $key" -H "Content-Type: application/json" -d "$body" \
    http://127.0.0.1:6366/admin/vram/reserve
exit 0
