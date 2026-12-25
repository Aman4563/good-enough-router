#!/bin/bash
# Two fetches at once, with the folder really taken, and a file fetched without a connection.
G="uv run --locked goodenough"
mkdir -p .cache/runs
flock .cache/runs/fetch.lock sleep 15 &
sleep 1
echo "== while another one holds the folder"
$G runs fetch openhands; echo "   exit $?"
wait
echo "== no connection, a file that isn't there yet"
HTTPS_PROXY=http://127.0.0.1:9 https_proxy=http://127.0.0.1:9 timeout 100 $G runs fetch openhands; echo "   exit $?"
echo "== afterwards"
$G runs fetch openhands; echo "   exit $?"
