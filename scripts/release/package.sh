#!/bin/sh
# Packs one release archive: forge-$TAG-$TARGET.tar.gz with
#   bin/forge (bin/forge.exe on Windows)
#   backend/<plugin>                       (primary stable 1.101.0 when STABLE_PLUGIN_DIR is set)
#   backend/<extra-toolchain>/<plugin>     (each TOOLCHAIN=DIR entry in EXTRA_PLUGINS)
#   backend/<nightly-toolchain>/<plugin>   (nightly, when STABLE_PLUGIN_DIR is set)
#   where <plugin> is librustc_codegen_forge.{dylib,so} or rustc_codegen_forge.dll
#   manifest.json    (version, channel, git sha, rustc toolchain(s), target)
#   README.md, LICENSE* (when present)
#
#   TAG=v0.1.6 CHANNEL=stable TARGET=aarch64-apple-darwin \
#   TARGET_DIR=target-release/release STABLE_PLUGIN_DIR=target-release-stable/release \
#   EXTRA_PLUGINS="1.100.1=target-release-1.100.1/release 1.99.1=target-release-1.99.1/release" \
#   OUT_DIR=dist scripts/release/package.sh
set -eu
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
: "${TAG:?TAG is required (v0.1.0, nightly-YYYY-MM-DD)}"
: "${TARGET:?TARGET is required (aarch64-apple-darwin, ...)}"
CHANNEL=${CHANNEL:-stable}
TARGET_DIR=${TARGET_DIR:-$ROOT/target/release}
STABLE_PLUGIN_DIR=${STABLE_PLUGIN_DIR:-}
STABLE_TOOLCHAIN=${STABLE_TOOLCHAIN:-1.101.0}
EXTRA_PLUGINS=${EXTRA_PLUGINS:-}
OUT_DIR=${OUT_DIR:-$ROOT/dist}
GIT_SHA=${GIT_SHA:-$(git -C "$ROOT" rev-parse HEAD)}
EXE=
case "$TARGET" in
    *-apple-darwin) PLUGIN=librustc_codegen_forge.dylib ;;
    *-linux-*) PLUGIN=librustc_codegen_forge.so ;;
    *-windows-msvc) PLUGIN=rustc_codegen_forge.dll; EXE=.exe ;;
    *) echo "package.sh: unsupported target $TARGET" >&2; exit 1 ;;
esac
NIGHTLY_TOOLCHAIN=$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")
NAME="forge-$TAG-$TARGET"

for f in "$TARGET_DIR/forge$EXE" "$TARGET_DIR/$PLUGIN"; do
    [ -f "$f" ] || { echo "package.sh: missing $f (build with --release first)" >&2; exit 1; }
done
if [ -n "$STABLE_PLUGIN_DIR" ]; then
    [ -f "$STABLE_PLUGIN_DIR/$PLUGIN" ] || { echo "package.sh: missing $STABLE_PLUGIN_DIR/$PLUGIN (build stable plugin with --release first)" >&2; exit 1; }
fi
SEEN_EXTRA=" "
set -f
for entry in $EXTRA_PLUGINS; do
    tc=${entry%%=*}
    dir=${entry#*=}
    if [ -z "$tc" ] || [ -z "$dir" ] || [ "$tc" = "$entry" ]; then
        echo "package.sh: invalid EXTRA_PLUGINS entry '$entry' (expected TOOLCHAIN=DIR)" >&2
        exit 1
    fi
    case "$tc" in
        *[!A-Za-z0-9._+-]*|-*|.*) echo "package.sh: invalid toolchain name '$tc' in EXTRA_PLUGINS" >&2; exit 1 ;;
    esac
    if [ "$tc" = "$NIGHTLY_TOOLCHAIN" ] || { [ -n "$STABLE_PLUGIN_DIR" ] && [ "$tc" = "$STABLE_TOOLCHAIN" ]; }; then
        echo "package.sh: EXTRA_PLUGINS entry '$tc' duplicates primary or nightly toolchain" >&2
        exit 1
    fi
    case "$SEEN_EXTRA" in
        *" $tc "*) echo "package.sh: duplicate toolchain '$tc' in EXTRA_PLUGINS" >&2; exit 1 ;;
    esac
    SEEN_EXTRA="$SEEN_EXTRA$tc "
    [ -f "$dir/$PLUGIN" ] || { echo "package.sh: missing $dir/$PLUGIN for toolchain $tc (build with --release first)" >&2; exit 1; }
done
set +f

mkdir -p "$OUT_DIR"
OUT_DIR=$(cd "$OUT_DIR" && pwd)
STAGE=$(mktemp -d "${TMPDIR:-/tmp}/forge-package.XXXXXX")
trap 'rm -rf "$STAGE"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

mkdir -p "$STAGE/bin" "$STAGE/backend"
cp "$TARGET_DIR/forge$EXE" "$STAGE/bin/forge$EXE"
chmod 755 "$STAGE/bin/forge$EXE"
if [ -n "$STABLE_PLUGIN_DIR" ]; then
    cp "$STABLE_PLUGIN_DIR/$PLUGIN" "$STAGE/backend/$PLUGIN"
    chmod 644 "$STAGE/backend/$PLUGIN"
    PRIMARY_TOOLCHAIN=$STABLE_TOOLCHAIN
    TOOLCHAINS_LIST="\"$STABLE_TOOLCHAIN\""
    set -f
    for entry in $EXTRA_PLUGINS; do
        tc=${entry%%=*}
        dir=${entry#*=}
        mkdir -p "$STAGE/backend/$tc"
        cp "$dir/$PLUGIN" "$STAGE/backend/$tc/$PLUGIN"
        chmod 644 "$STAGE/backend/$tc/$PLUGIN"
        TOOLCHAINS_LIST="$TOOLCHAINS_LIST, \"$tc\""
    done
    set +f
    mkdir -p "$STAGE/backend/$NIGHTLY_TOOLCHAIN"
    cp "$TARGET_DIR/$PLUGIN" "$STAGE/backend/$NIGHTLY_TOOLCHAIN/$PLUGIN"
    chmod 644 "$STAGE/backend/$NIGHTLY_TOOLCHAIN/$PLUGIN"
    TOOLCHAINS_JSON="[$TOOLCHAINS_LIST, \"$NIGHTLY_TOOLCHAIN\"]"
else
    cp "$TARGET_DIR/$PLUGIN" "$STAGE/backend/$PLUGIN"
    chmod 644 "$STAGE/backend/$PLUGIN"
    PRIMARY_TOOLCHAIN=$NIGHTLY_TOOLCHAIN
    TOOLCHAINS_LIST="\"$NIGHTLY_TOOLCHAIN\""
    set -f
    for entry in $EXTRA_PLUGINS; do
        tc=${entry%%=*}
        dir=${entry#*=}
        mkdir -p "$STAGE/backend/$tc"
        cp "$dir/$PLUGIN" "$STAGE/backend/$tc/$PLUGIN"
        chmod 644 "$STAGE/backend/$tc/$PLUGIN"
        TOOLCHAINS_LIST="$TOOLCHAINS_LIST, \"$tc\""
    done
    set +f
    TOOLCHAINS_JSON="[$TOOLCHAINS_LIST]"
fi
for f in "$ROOT"/README.md "$ROOT"/LICENSE*; do
    [ -f "$f" ] && cp "$f" "$STAGE/"
done
cat > "$STAGE/manifest.json" <<JSON
{
  "name": "forge",
  "version": "$TAG",
  "channel": "$CHANNEL",
  "git_sha": "$GIT_SHA",
  "rustc_toolchain": "$PRIMARY_TOOLCHAIN",
  "rustc_toolchains": $TOOLCHAINS_JSON,
  "target": "$TARGET",
  "built_at": "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
}
JSON

# Stable entry order and owner so the archive does not depend on the builder.
(cd "$STAGE" && find . -type f | LC_ALL=C sort > "$STAGE.list")
if tar --version 2>/dev/null | grep -q 'GNU tar'; then
    tar -C "$STAGE" --owner=0 --group=0 --numeric-owner -czf "$OUT_DIR/$NAME.tar.gz" -T "$STAGE.list"
else
    tar -C "$STAGE" --uid 0 --gid 0 -czf "$OUT_DIR/$NAME.tar.gz" -T "$STAGE.list"
fi
rm -f "$STAGE.list"
echo "$OUT_DIR/$NAME.tar.gz"
