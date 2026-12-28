#!/bin/sh
# BloodTorch local gate: check, release tests, release build, CLI smoke.
# No Python, no network. Set BLOOD_BIN to override compiler discovery.
set -eu

ROOT=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
PINNED_BLOOD_VERSION="0.0.25"

find_blood() {
    if [ -n "${BLOOD_BIN:-}" ]; then
        printf '%s\n' "$BLOOD_BIN"
    elif command -v blood >/dev/null 2>&1; then
        command -v blood
    elif [ -x "$HOME/.blood/bin/blood" ]; then
        printf '%s\n' "$HOME/.blood/bin/blood"
    elif [ -x "$HOME/.blood/toolchains/v$PINNED_BLOOD_VERSION/blood" ]; then
        printf '%s\n' "$HOME/.blood/toolchains/v$PINNED_BLOOD_VERSION/blood"
    else
        echo "error: Blood $PINNED_BLOOD_VERSION not found." >&2
        echo "Install it with the pinned installer in README.md, or set BLOOD_BIN." >&2
        exit 1
    fi
}

BLOOD=$(find_blood)
VERSION_LINE=$("$BLOOD" --version 2>&1 | head -n 1)
echo "compiler: $BLOOD"
echo "version:  $VERSION_LINE"
case "$VERSION_LINE" in
    "blood $PINNED_BLOOD_VERSION"|"blood $PINNED_BLOOD_VERSION "*)
        ;;
    *)
        if [ "${BLOODTORCH_ALLOW_TOOLCHAIN_MISMATCH:-0}" = "1" ]; then
            echo "warning: toolchain mismatch allowed for upgrade experiment" >&2
        else
            echo "error: BloodTorch pins Blood $PINNED_BLOOD_VERSION." >&2
            echo "Set BLOODTORCH_ALLOW_TOOLCHAIN_MISMATCH=1 only for an explicit upgrade experiment." >&2
            exit 1
        fi
        ;;
esac

cd "$ROOT/src"
"$BLOOD" check
"$BLOOD" test --release
"$BLOOD" build --release -o "$ROOT/bloodtorch"

# CLI writes to stderr in 0.1.0; capture both streams for smoke checks.
HELLO=$("$ROOT/bloodtorch" hello 2>&1)
[ "$HELLO" = "BloodTorch ok" ] || { echo "error: hello smoke failed: $HELLO" >&2; exit 1; }
echo "$HELLO"

EXAMPLE=$("$ROOT/bloodtorch" example 2>&1)
echo "$EXAMPLE"
case "$EXAMPLE" in
    example,mlp,first_loss=*,last_loss=*,params=387) ;;
    *) echo "error: example smoke failed" >&2; exit 1 ;;
esac

if "$ROOT/bloodtorch" __unknown_command__ >/dev/null 2>&1; then
    echo "error: unknown command unexpectedly succeeded" >&2
    exit 1
fi

echo "ok: BloodTorch check + tests + build + smoke"
