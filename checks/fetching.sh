#!/bin/bash
# Fetching, tried through the command itself: what the user sees, and what is left behind.
run() { # title, then the command
  local title="$1"; shift
  local out code
  out=$("$@" 2>&1); code=$?
  echo "== $title"
  echo "   exit $code, $(printf '%s\n' "$out" | wc -l) lines, traceback: $(printf '%s' "$out" | grep -c Traceback)"
  printf '%s\n' "$out" | tail -4 | cut -c1-330 | sed 's/^/   | /'
}
G="uv run --locked goodenough"
C=.cache/runs

run "the first time" $G runs fetch openhands
printf 'x' >> $C/openhands/instances.parquet
run "a wrong file in the cache, fetch" $G runs fetch openhands
run "a wrong file in the cache, count" $G runs count openhands
rm $C/openhands/instances.parquet
run "deleted and fetched again, as told" $G runs fetch openhands

$G runs fetch rebench > first.txt 2>&1 &
first=$!
sleep 4
run "a second fetch in the same folder" $G runs fetch bfcl-requests
wait $first; echo "   the first one ended with $?: $(tail -1 first.txt)"

run "no connection, a file" env HTTPS_PROXY=http://127.0.0.1:9 https_proxy=http://127.0.0.1:9 $G runs fetch bfcl-requests
run "no connection, a day" env HTTPS_PROXY=http://127.0.0.1:9 https_proxy=http://127.0.0.1:9 $G runs fetch bfcl --day 2024-10-04

rm -r $C/bfcl.git
mkdir -p $C/bfcl.git && git -C $C/bfcl.git init --quiet --bare
run "stopped right after git init, then again" $G runs fetch bfcl --day 2024-10-04

rm -r $C/bfcl.git
$G runs fetch bfcl --day 2024-10-21 > killed.txt 2>&1 &
sleep 9
pkill -9 -P $! ; kill -9 $! 2>/dev/null
wait $! 2>/dev/null
sleep 1
echo "   after a kill: $(find $C/bfcl.git -name 'tmp_*' | wc -l) half packs, git still running: $(pgrep -c -f 'index-pack|fetch-pack' || true)"
touch $C/bfcl.git/objects/pack/tmp_pack_left
run "killed in the middle, then again" $G runs fetch bfcl --day 2024-10-21
echo "   half packs left: $(find $C/bfcl.git -name 'tmp_*' | wc -l)"

mkdir -p small && sudo mount -t tmpfs -o size=40m,uid=$(id -u) tmpfs small
mv $C kept && ln -s "$PWD/small" $C
run "a full disk, a file" $G runs fetch rebench
echo "   left: $(find small -type f -printf '%f %k KB, ')"
find small -mindepth 1 -delete
run "a full disk, a day" $G runs fetch bfcl --day 2025-06-14
echo "   half packs left: $(find small -name 'tmp_*' | wc -l), used: $(du -sm small | cut -f1) MB"
