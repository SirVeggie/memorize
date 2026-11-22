#!/bin/sh
# The kill method of Sunshine's VRAM reservation (see sunshine-prep.sh): stop Sunshine to free what its encoder holds,
# then start it again, so it's there for the next connection. It's started through Hyprland when that runs, so it
# gets the desktop session's environment and isn't a child of Memorize; otherwise detached with setsid.
pkill -TERM -x sunshine
i=0
while pgrep -x sunshine >/dev/null && [ $i -lt 20 ]; do sleep 0.5; i=$((i + 1)); done
pkill -KILL -x sunshine && sleep 0.5

export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}
sig=${HYPRLAND_INSTANCE_SIGNATURE:-$(ls "$XDG_RUNTIME_DIR/hypr" 2>/dev/null | head -1)}
if [ -n "$sig" ] && command -v hyprctl >/dev/null &&
   HYPRLAND_INSTANCE_SIGNATURE=$sig hyprctl dispatch 'hl.dsp.exec_cmd("sunshine")' >/dev/null 2>&1; then
    exit 0
fi
setsid -f sunshine >/dev/null 2>&1 </dev/null
