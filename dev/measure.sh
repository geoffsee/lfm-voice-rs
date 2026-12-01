#!/bin/sh
# Development only: fresh-process measurements of the release CLI.
# Usage: dev/measure.sh <output-dir> [device]. Runs sequentially; do not run other GPU work concurrently.
# Build first: cargo build --release --features metal   (or --features cuda on Linux)
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
BIN="$ROOT/target/release/lfm-voice"
OUT=${1:-"$ROOT/tmp/measure"}
DEVICE=${2:-auto}
mkdir -p "$OUT"
case "$(uname)" in
  Darwin) TIME="/usr/bin/time -l"; LOAD="sysctl -n vm.loadavg" ;;
  *)
    LOAD="cat /proc/loadavg"
    if [ -x /usr/bin/time ]; then
      TIME="/usr/bin/time -v"
    else
      # GNU time is not always installed; report the child's peak RSS the same way.
      TIME="python3 -c 'import resource,subprocess,sys; c=subprocess.run(sys.argv[1:]).returncode; print(\"Maximum resident set size (kbytes):\", resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss); sys.exit(c)'"
    fi ;;
esac
run() {
  name=$1; shift
  {
    echo "## $name"
    echo "load_before: $($LOAD)"
    eval "$TIME" '"$BIN"' --device '"$DEVICE"' '"$@"' 2>&1
    echo "exit: $?"
    echo "load_after: $($LOAD)"
  } > "$OUT/$name.log" 2>&1
}
for i in 1 2; do
  run "short-female-$i" --file "$ROOT/dev/texts/short.txt" --voice female --seed 1 --repeat 3
  run "short-male-$i" --file "$ROOT/dev/texts/short.txt" --voice male --seed 2 --repeat 3
  run "long400-female-$i" --file "$ROOT/dev/texts/long400.txt" --voice female --seed 3 --repeat 2
  run "long400-male-$i" --file "$ROOT/dev/texts/long400.txt" --voice male --seed 4 --repeat 2
done
run "unseeded-long400" --file "$ROOT/dev/texts/long400.txt" --repeat 2 --output "$OUT/unseeded-long400.wav"
run "cancel-generation" --file "$ROOT/dev/texts/long400.txt" --seed 3 --repeat 2 --cancel-after-ms 3000
run "cancel-backpressure" --file "$ROOT/dev/texts/long400.txt" --seed 3 --consumer-delay-ms 2000 --cancel-after-ms 8000
run "slow-consumer" --file "$ROOT/dev/texts/short.txt" --seed 1 --repeat 2 --consumer-delay-ms 600
if [ "$(uname)" = Darwin ]; then
  # Network denied by the macOS sandbox and an empty environment: no Python, no service.
  {
    echo "## offline-sandbox"
    env -i HOME="$HOME" HF_HUB_CACHE="${HF_HUB_CACHE:-$HOME/.cache/huggingface/hub}" \
      /usr/bin/sandbox-exec -p '(version 1)(allow default)(deny network*)' \
      "$BIN" --device "$DEVICE" --file "$ROOT/dev/texts/short.txt" --voice male --seed 2 --output "$OUT/offline-male.wav" 2>&1
    echo "exit: $?"
    echo "linked libraries:"; otool -L "$BIN"
  } > "$OUT/offline-sandbox.log" 2>&1
fi
