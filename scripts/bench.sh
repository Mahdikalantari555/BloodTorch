#!/bin/sh
# Standard BloodTorch hardware report. Writes a local Markdown file only;
# nothing is uploaded. Usage: scripts/bench.sh [quick|full] [output.md]
set -eu

ROOT=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
MODE=${1:-quick}
OUT=${2:-"$ROOT/benchmark-report.md"}
PINNED_BLOOD_VERSION="0.0.25"

case "$MODE" in
    quick) BENCH_CMD="bench-quick" ;;
    full) BENCH_CMD="bench" ;;
    *) echo "usage: $0 [quick|full] [output.md]" >&2; exit 2 ;;
esac
case "$OUT" in
    /*) ;;
    *) OUT="$ROOT/$OUT" ;;
esac

# Build + smoke first; a benchmark from a broken tree is not a report.
"$ROOT/scripts/test.sh" >/tmp/bloodtorch-test.$$.log 2>&1 || {
    cat /tmp/bloodtorch-test.$$.log >&2
    rm -f /tmp/bloodtorch-test.$$.log
    echo "error: test gate failed; no benchmark report written" >&2
    exit 1
}
# Strip local paths so reports are safe to post publicly.
TEST_LOG=$(sed -e "s|$ROOT|.|g" -e "s|$HOME|~|g" /tmp/bloodtorch-test.$$.log)
rm -f /tmp/bloodtorch-test.$$.log

if [ -n "${BLOOD_BIN:-}" ]; then
    BLOOD=$BLOOD_BIN
elif command -v blood >/dev/null 2>&1; then
    BLOOD=$(command -v blood)
elif [ -x "$HOME/.blood/bin/blood" ]; then
    BLOOD="$HOME/.blood/bin/blood"
else
    BLOOD="$HOME/.blood/toolchains/v$PINNED_BLOOD_VERSION/blood"
fi

cpu_model() {
    if [ -r /proc/cpuinfo ]; then
        awk -F: '/model name/ {gsub(/^ +/, "", $2); print $2; exit}' /proc/cpuinfo
    elif command -v sysctl >/dev/null 2>&1; then
        sysctl -n machdep.cpu.brand_string 2>/dev/null || echo unknown
    else
        echo unknown
    fi
}

cpu_cores() {
    if command -v getconf >/dev/null 2>&1; then
        getconf _NPROCESSORS_ONLN 2>/dev/null || echo unknown
    elif command -v sysctl >/dev/null 2>&1; then
        sysctl -n hw.logicalcpu 2>/dev/null || echo unknown
    else
        echo unknown
    fi
}

ram_total() {
    if [ -r /proc/meminfo ]; then
        awk '/MemTotal/ {printf "%.1f GiB\n", $2/1048576; exit}' /proc/meminfo
    elif command -v sysctl >/dev/null 2>&1; then
        bytes=$(sysctl -n hw.memsize 2>/dev/null || echo 0)
        awk -v b="$bytes" 'BEGIN { if (b > 0) printf "%.1f GiB\n", b/1073741824; else print "unknown" }'
    else
        echo unknown
    fi
}

os_name() {
    if [ -r /etc/os-release ]; then
        # shellcheck disable=SC1091
        . /etc/os-release
        printf '%s\n' "${PRETTY_NAME:-unknown}"
    elif command -v sw_vers >/dev/null 2>&1; then
        printf 'macOS %s\n' "$(sw_vers -productVersion 2>/dev/null || echo unknown)"
    else
        uname -s
    fi
}

COMMIT="unknown (not a git checkout)"
if command -v git >/dev/null 2>&1 && git -C "$ROOT" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    COMMIT=$(git -C "$ROOT" rev-parse HEAD 2>/dev/null || echo unknown)
    if [ -n "$(git -C "$ROOT" status --porcelain 2>/dev/null)" ]; then
        COMMIT="$COMMIT (dirty tree)"
    fi
fi

CLANG_VERSION="not found"
if command -v clang >/dev/null 2>&1; then
    CLANG_VERSION=$(clang --version 2>&1 | head -n 1)
fi

BINARY_BYTES=$(wc -c < "$ROOT/bloodtorch" | tr -d ' ')
EXAMPLE=$("$ROOT/bloodtorch" example 2>&1)
BENCH_OUTPUT=$("$ROOT/bloodtorch" "$BENCH_CMD" 2>&1)

mkdir -p "$(dirname -- "$OUT")"
{
    echo "# BloodTorch hardware report"
    echo
    echo "- Date (UTC): $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
    echo "- Mode: $MODE (\`bloodtorch $BENCH_CMD\`)"
    echo "- Commit: $COMMIT"
    echo "- Blood: $("$BLOOD" --version 2>&1 | head -n 1)"
    echo "- Clang: $CLANG_VERSION"
    echo "- OS: $(os_name)"
    echo "- Kernel: $(uname -srm)"
    echo "- CPU: $(cpu_model)"
    echo "- Logical cores: $(cpu_cores)"
    echo "- RAM: $(ram_total)"
    echo "- Binary bytes: $BINARY_BYTES"
    echo "- Power/virtualization/load notes: _fill in before posting_"
    echo
    echo "## Test gate"
    echo
    echo '```text'
    printf '%s\n' "$TEST_LOG"
    echo '```'
    echo
    echo "## Example"
    echo
    echo '```text'
    printf '%s\n' "$EXAMPLE"
    echo '```'
    echo
    echo "## Benchmark"
    echo
    echo '```text'
    printf '%s\n' "$BENCH_OUTPUT"
    echo '```'
} > "$OUT"

echo "wrote $OUT"
echo "Review it for private hostnames/paths and fill in power/virtualization/load notes before posting."
