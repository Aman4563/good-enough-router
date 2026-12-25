#!/usr/bin/env bash
# Fetch recorded runs onto a disk that is too small, and twice at once. Shows messages and sizes.
set -u
DAY=2024-10-21
PACKS=.cache/runs/bfcl.git/objects/pack

disk() { # size
  sudo mount -t tmpfs -o "size=$1,uid=$(id -u),mode=755" tmpfs .cache/runs
}
left() {
  echo "left by broken downloads: $(find "$PACKS" -name 'tmp_*' | wc -l) files; $(df -h --output=used,size .cache/runs | tail -1)"
}

mkdir -p .cache/runs
echo "== the small files on a disk of 3 MB"
disk 3m
uv run goodenough runs fetch
echo "exit $?; $(df -h --output=used,size .cache/runs | tail -1)"
sudo mount -o remount,size=64m .cache/runs
echo "== again, with room"
uv run goodenough runs fetch
echo "exit $?"
echo "== one day on a disk of 64 MB"
uv run goodenough runs fetch bfcl --day "$DAY"
echo "exit $?"
left
sudo mount -o remount,size=9g .cache/runs
echo "== again, with room, and a second one at the same time"
uv run goodenough runs fetch bfcl --day "$DAY" > first.txt 2>&1 &
first=$!
sleep 3
uv run goodenough runs fetch bfcl --day "$DAY"
echo "second: exit $?"
wait "$first"
echo "first: exit $?"
cat first.txt
left
