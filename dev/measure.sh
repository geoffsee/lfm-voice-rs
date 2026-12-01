#!/bin/sh
# Development only: fresh-process measurements of the release CLI.
# Usage: dev/measure.sh <output-dir>. Runs sequentially; do not run other GPU work concurrently.
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
BIN="$ROOT/target/release/lfm-voice"
OUT=${1:-"$ROOT/tmp/measure"}
mkdir -p "$OUT"
run() {
  name=$1; shift
  {
    echo "## $name"
    echo "load_before: $(sysctl -n vm.loadavg)"
    /usr/bin/time -l "$BIN" "$@" 2>&1
    echo "exit: $?"
    echo "load_after: $(sysctl -n vm.loadavg)"
  } > "$OUT/$name.log" 2>&1
}
for i in 1 2; do
  run "short-female-$i" --file "$ROOT/dev/texts/short.txt" --voice female --seed 1 --repeat 3
  run "short-male-$i" --file "$ROOT/dev/texts/short.txt" --voice male --seed 2 --repeat 3
  run "long400-female-$i" --file "$ROOT/dev/texts/long400.txt" --voice female --seed 3 --repeat 2
  run "long400-male-$i" --file "$ROOT/dev/texts/long400.txt" --voice male --seed 4 --repeat 2
done
run "unseeded-long400" --file "$ROOT/dev/texts/long400.txt" --repeat 2 --output "$OUT/unseeded-long400.wav"
run "cancel-generation" --file "$ROOT/dev/texts/long400.txt" --seed 3 --cancel-after-ms 3000
run "cancel-backpressure" --file "$ROOT/dev/texts/long400.txt" --seed 3 --consumer-delay-ms 2000 --cancel-after-ms 5000
run "slow-consumer" --file "$ROOT/dev/texts/short.txt" --seed 1 --consumer-delay-ms 400
# Network denied by the macOS sandbox and an empty environment: no Python, no service.
{
  echo "## offline-sandbox"
  env -i HOME="$HOME" /usr/bin/sandbox-exec -p '(version 1)(allow default)(deny network*)' \
    "$BIN" --file "$ROOT/dev/texts/short.txt" --voice male --seed 2 --output "$OUT/offline-male.wav" 2>&1
  echo "exit: $?"
  echo "linked libraries:"; otool -L "$BIN"
} > "$OUT/offline-sandbox.log" 2>&1
