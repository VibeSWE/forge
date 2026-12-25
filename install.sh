#!/bin/sh
# Forge installer.
#
#   curl --proto '=https' --tlsv1.2 -fsSL https://raw.githubusercontent.com/0xtlt/forge/main/install.sh | sh
#   curl --proto '=https' --tlsv1.2 -fsSL .../install.sh | sh -s -- --version v0.1.0
#   curl --proto '=https' --tlsv1.2 -fsSL .../install.sh | sh -s -- --nightly
#   curl --proto '=https' --tlsv1.2 -fsSL .../install.sh | sh -s -- --bin-name rforge
#
# Environment:
#   FORGE_VERSION   release tag (v0.1.0), `latest` (default) or `nightly`
#   FORGE_HOME      install root (default ~/.forge)
#   FORGE_REPO      GitHub repository (default 0xtlt/forge)
#   FORGE_BIN_NAME  binary name in $FORGE_HOME/bin (default `forge`, with `rforge` alias)
#
# Downloads forge-<tag>-<target>.tar.gz and SHA256SUMS.txt from the GitHub
# release, checks the archive's SHA-256, unpacks it into $FORGE_HOME and runs
# `forge setup`. Updates later: `forge self-update`.
set -eu

# Everything runs from main, so a truncated `curl | sh` download runs nothing.
main() {
    say() { printf 'forge-install: %s\n' "$*" >&2; }
    die() { say "error: $*"; exit 1; }


    FORGE_REPO=${FORGE_REPO:-0xtlt/forge}
    case "$FORGE_REPO" in
        */*/*|/*|*/|.*|*/.*|*[!A-Za-z0-9._/-]*) die "FORGE_REPO must look like owner/repo, got '$FORGE_REPO'" ;;
        */*) ;;
        *) die "FORGE_REPO must look like owner/repo, got '$FORGE_REPO'" ;;
    esac
    FORGE_HOME=${FORGE_HOME:-$HOME/.forge}
    VERSION=${FORGE_VERSION:-latest}
    BIN_NAME=${FORGE_BIN_NAME:-forge}

    usage() {
        cat <<'USAGE'
usage: install.sh [--version TAG | --nightly] [--bin-name NAME] [--help]
  --version TAG    install that release (v0.1.0; also FORGE_VERSION)
  --nightly        install the latest nightly pre-release (FORGE_VERSION=nightly)
  --bin-name NAME  install only as NAME in $FORGE_HOME/bin (also FORGE_BIN_NAME; default: forge + rforge alias)
environment: FORGE_HOME (default ~/.forge), FORGE_REPO (default 0xtlt/forge), FORGE_BIN_NAME (default forge)
USAGE
    }

    while [ $# -gt 0 ]; do
        case "$1" in
            --version) [ $# -ge 2 ] || die "--version needs a tag"; VERSION=$2; shift 2 ;;
            --version=*) VERSION=${1#--version=}; shift ;;
            --nightly) VERSION=nightly; shift ;;
            --bin-name) [ $# -ge 2 ] || die "--bin-name needs a name"; BIN_NAME=$2; shift 2 ;;
            --bin-name=*) BIN_NAME=${1#--bin-name=}; shift ;;
            -h|--help) usage; exit 0 ;;
            *) usage >&2; die "unknown argument: $1" ;;
        esac
    done

    to_lower() {
        printf '%s' "$1" | tr 'ABCDEFGHIJKLMNOPQRSTUVWXYZ' 'abcdefghijklmnopqrstuvwxyz'
    }

    is_reserved_bin_name() {
        res_lc=$(to_lower "$1")
        res_stem=${res_lc%.exe}
        case "$res_stem" in
            cc|c++|gcc|g++|clang|clang++|ld|lld|cargo|rustc|rustup|con|prn|aux|nul|com[1-9]|lpt[1-9])
                return 0
                ;;
            *)
                return 1
                ;;
        esac
    }

    is_valid_bin_name() {
        case "$1" in
            [abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789]*) ;;
            *) return 1 ;;
        esac
        case "$1" in
            *[!abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-]*) return 1 ;;
        esac
        if is_reserved_bin_name "$1"; then
            return 1
        fi
        return 0
    }

    case "$BIN_NAME" in
        [abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789]*) ;;
        *) die "invalid binary name '$BIN_NAME': must match ^[A-Za-z0-9][A-Za-z0-9._-]*$" ;;
    esac
    case "$BIN_NAME" in
        *[!abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-]*)
            die "invalid binary name '$BIN_NAME': must match ^[A-Za-z0-9][A-Za-z0-9._-]*$"
            ;;
    esac
    if is_reserved_bin_name "$BIN_NAME"; then
        die "invalid binary name '$BIN_NAME': reserved name cannot be used"
    fi
    BIN_NAME_LC=$(to_lower "$BIN_NAME")
    if [ "$BIN_NAME_LC" = "forge" ]; then
        BIN_NAME="forge"
    fi

    need() { command -v "$1" >/dev/null 2>&1 || die "$1 is required"; }
    need curl
    need tar
    need uname
    need mktemp

    case "$(uname -s)-$(uname -m)" in
        Darwin-arm64|Darwin-aarch64) TARGET=aarch64-apple-darwin; EXT=dylib ;;
        Linux-x86_64|Linux-amd64) TARGET=x86_64-unknown-linux-gnu; EXT=so ;;
        Linux-aarch64|Linux-arm64) TARGET=aarch64-unknown-linux-gnu; EXT=so ;;
        *) die "no prebuilt Forge for $(uname -s) $(uname -m): build it from source (https://github.com/$FORGE_REPO#quick-start)" ;;
    esac
    if [ "$TARGET" != aarch64-apple-darwin ] && command -v ldd >/dev/null 2>&1 && ldd --version 2>&1 | grep -qi musl; then
        die "the Linux release needs glibc; build Forge from source on musl systems"
    fi

    # -q first: no ~/.curlrc (a proxy, `insecure`) in the way of the download.
    fetch() { curl -q --proto '=https' --tlsv1.2 -fsSL --retry 3 --connect-timeout 15 --max-time 300 "$@"; }

    case "$VERSION" in
        latest|stable|"")
            url=$(fetch -o /dev/null -w '%{url_effective}' "https://github.com/$FORGE_REPO/releases/latest") \
                || die "could not reach github.com/$FORGE_REPO"
            case "$url" in
                */releases/tag/*) TAG=${url##*/releases/tag/} ;;
                *) die "$FORGE_REPO has no stable release yet; try --nightly" ;;
            esac
            ;;
        nightly|NIGHTLY)
            page=1
            found=""
            while :; do
                json=$(fetch "https://api.github.com/repos/$FORGE_REPO/releases?per_page=100&page=$page") \
                    || die "could not list releases for $FORGE_REPO. If GitHub rate-limited the request, pin a build with --version nightly-YYYY-MM-DD"
                # Ignore escaped quotes, then split only outside strings so a
                # release body cannot introduce fields or object boundaries.
                rows=$(printf '%s\n' "$json" | tr -d '\r' | LC_ALL=C awk -F '"' '
                    {
                        gsub(/\\./, "?")
                        for (i = 1; i <= NF; i++) {
                            part = $i
                            if (i % 2) gsub(/[,{}]/, "\n&\n", part)
                            printf "%s%s", part, (i == NF ? ORS : FS)
                        }
                    }' | LC_ALL=C awk '
                    function val(s) { sub(/^[^:]*:[ \t]*"?/, "", s); sub(/"?[ \t]*$/, "", s); return s }
                    $0 == "{" {
                        if (++depth == 1) {
                            count++
                            tag = draft = pre = published = ""
                            id = 0
                        }
                        next
                    }
                    $0 == "}" {
                        if (--depth == 0 && draft == "false" && pre == "true" &&
                            tag ~ /^nightly(-[0-9][0-9][0-9][0-9]-(0[1-9]|1[0-2])-(0[1-9]|[12][0-9]|3[01])(-[A-Za-z0-9][A-Za-z0-9._+-]*)?)?$/)
                            print substr(tag, 1, 18), published, id, tag
                        next
                    }
                    depth != 1 { next }
                    /^[ \t]*"tag_name"[ \t]*:/ { tag = val($0) }
                    /^[ \t]*"draft"[ \t]*:/ { draft = val($0) }
                    /^[ \t]*"prerelease"[ \t]*:/ { pre = val($0) }
                    /^[ \t]*"published_at"[ \t]*:/ { published = val($0) }
                    /^[ \t]*"id"[ \t]*:/ { id = val($0) }
                    END { print "count", count + 0 }')
                found="$found
$rows"
                case "$rows" in *"count 100") page=$((page + 1)) ;; *) break ;; esac
            done
            # Rank by date, publication time and numeric release ID, like self-update.
            TAG=$(printf '%s\n' "$found" | grep '^nightly' | LC_ALL=C sort -t ' ' -k1,1 -k2,2 -k3,3n | tail -n 1 | cut -d' ' -f4)
            [ -n "$TAG" ] || die "$FORGE_REPO has no nightly pre-release yet"
            ;;
        [0-9]*) TAG=v$VERSION ;;
        *) TAG=$VERSION ;;
    esac
    case "$TAG" in
        *[!A-Za-z0-9._+-]*|-*|.*) die "not a release tag: $TAG" ;;
    esac

    if command -v sha256sum >/dev/null 2>&1; then
        sha256() { sha256sum "$1" | cut -d' ' -f1; }
    elif command -v shasum >/dev/null 2>&1; then
        sha256() { shasum -a 256 "$1" | cut -d' ' -f1; }
    else
        die "sha256sum or shasum is required to verify the download"
    fi

    ASSET="forge-$TAG-$TARGET.tar.gz"
    BASE="https://github.com/$FORGE_REPO/releases/download/$TAG"

    # Private, and on the same file system as $FORGE_HOME so the final moves
    # are renames.
    umask 077
    mkdir -p "$FORGE_HOME"
    chmod 700 "$FORGE_HOME"
    STAGE=$(mktemp -d "$FORGE_HOME/.install.XXXXXX")
    trap 'rm -rf "$STAGE"' EXIT
    trap 'exit 129' HUP
    trap 'exit 130' INT
    trap 'exit 143' TERM

    say "installing Forge $TAG for $TARGET into $FORGE_HOME"
    fetch -o "$STAGE/SHA256SUMS.txt" "$BASE/SHA256SUMS.txt" || die "could not download $BASE/SHA256SUMS.txt"
    fetch -o "$STAGE/$ASSET" "$BASE/$ASSET" || die "could not download $BASE/$ASSET"

    expected=$(awk -v f="$ASSET" '{ n = $2; sub(/^\*/, "", n); if (n == f) { print tolower($1); exit } }' "$STAGE/SHA256SUMS.txt")
    [ -n "$expected" ] || die "SHA256SUMS.txt does not list $ASSET"
    actual=$(sha256 "$STAGE/$ASSET" | tr 'A-F' 'a-f')
    if [ "$expected" != "$actual" ]; then
        die "SHA-256 MISMATCH for $ASSET
  expected $expected
  got      $actual
The download is corrupt or has been tampered with. Nothing was installed."
    fi
    say "SHA-256 verified ($actual)"

    mkdir "$STAGE/unpacked"
    tar -xzf "$STAGE/$ASSET" -C "$STAGE/unpacked" || die "could not unpack $ASSET"
    PLUGIN="librustc_codegen_forge.$EXT"
    for d in bin backend; do
        [ -d "$STAGE/unpacked/$d" ] && [ ! -L "$STAGE/unpacked/$d" ] || die "$ASSET has an invalid $d directory"
    done
    for f in bin/forge "backend/$PLUGIN"; do
        [ -f "$STAGE/unpacked/$f" ] && [ ! -L "$STAGE/unpacked/$f" ] || die "$ASSET has no $f"
    done
    chmod 755 "$STAGE/unpacked/bin/forge"
    chmod 644 "$STAGE/unpacked/backend/$PLUGIN"
    "$STAGE/unpacked/bin/forge" --forge-version >/dev/null 2>&1 || die "the forge binary in $ASSET does not run on this machine"
    if [ "$BIN_NAME" != "forge" ]; then
        if ! "$STAGE/unpacked/bin/forge" setup --supports-bin-name >/dev/null 2>&1; then
            die "Forge $TAG does not support custom --bin-name installs; install with --nightly or a release that supports --bin-name (nothing was changed)"
        fi
    fi

    PREV_BIN_NAME=""
    if [ -f "$FORGE_HOME/bin-name" ] && [ ! -L "$FORGE_HOME/bin-name" ]; then
        raw_prev=$(head -n 1 "$FORGE_HOME/bin-name" 2>/dev/null | tr -d '\r\n' || true)
        if is_valid_bin_name "$raw_prev"; then
            PREV_BIN_NAME=$raw_prev
        fi
    fi

    # Each mv is a rename over the old file: a build that runs meanwhile loads
    # the old file or the new one, never half of one.
    mkdir -p "$FORGE_HOME/bin" "$FORGE_HOME/backend"
    [ ! -L "$FORGE_HOME/bin" ] || die "refusing to install into symlinked directory: $FORGE_HOME/bin"
    [ ! -L "$FORGE_HOME/backend" ] || die "refusing to install into symlinked directory: $FORGE_HOME/backend"
    for extra in "$STAGE"/unpacked/backend/*/"$PLUGIN"; do
        [ -e "$extra" ] || continue
        extra_dir=$(dirname "$extra")
        [ -d "$extra_dir" ] && [ ! -L "$extra_dir" ] || die "$ASSET has an invalid backend directory: $extra_dir"
        [ -f "$extra" ] && [ ! -L "$extra" ] || die "$ASSET has an invalid backend file: $extra"
        sub=$(basename "$extra_dir")
        case "$sub" in
            *[!A-Za-z0-9._+-]*|-*|.*) die "$ASSET has an invalid backend directory: $sub" ;;
        esac
        chmod 644 "$extra"
        mkdir -p "$FORGE_HOME/backend/$sub"
        [ ! -L "$FORGE_HOME/backend/$sub" ] || die "refusing to install into symlinked directory: $FORGE_HOME/backend/$sub"
        mv -f "$extra" "$FORGE_HOME/backend/$sub/$PLUGIN"
    done
    mv -f "$STAGE/unpacked/backend/$PLUGIN" "$FORGE_HOME/backend/$PLUGIN"

    BIN_PATH="$FORGE_HOME/bin/$BIN_NAME"
    if [ -d "$BIN_PATH" ] && [ ! -L "$BIN_PATH" ]; then
        die "refusing to overwrite directory: $BIN_PATH"
    fi
    mv -f -- "$STAGE/unpacked/bin/forge" "$BIN_PATH"
    if [ "$BIN_NAME" = "forge" ]; then
        RFORGE_PATH="$FORGE_HOME/bin/rforge"
        if [ -d "$RFORGE_PATH" ] && [ ! -L "$RFORGE_PATH" ]; then
            die "refusing to overwrite directory: $RFORGE_PATH"
        fi
        ln -s forge "$STAGE/rforge"
        mv -f -- "$STAGE/rforge" "$RFORGE_PATH"
        rm -f -- "$FORGE_HOME/bin-name"
        if [ -n "$PREV_BIN_NAME" ]; then
            PREV_LC=$(to_lower "$PREV_BIN_NAME")
            if [ "$PREV_LC" != "forge" ] && [ "$PREV_LC" != "rforge" ]; then
                if [ -f "$FORGE_HOME/bin/$PREV_BIN_NAME" ] || [ -L "$FORGE_HOME/bin/$PREV_BIN_NAME" ]; then
                    rm -f -- "$FORGE_HOME/bin/$PREV_BIN_NAME"
                fi
            fi
        fi
    else
        printf '%s\n' "$BIN_NAME" > "$STAGE/bin-name"
        chmod 600 "$STAGE/bin-name"
        mv -f -- "$STAGE/bin-name" "$FORGE_HOME/bin-name"
        if [ -f "$FORGE_HOME/bin/forge" ] || [ -L "$FORGE_HOME/bin/forge" ]; then
            rm -f -- "$FORGE_HOME/bin/forge"
        fi
        if [ -L "$FORGE_HOME/bin/rforge" ] && command -v readlink >/dev/null 2>&1 \
            && [ "$(readlink "$FORGE_HOME/bin/rforge" 2>/dev/null || true)" = "forge" ]; then
            rm -f -- "$FORGE_HOME/bin/rforge"
        fi
        if [ -n "$PREV_BIN_NAME" ]; then
            PREV_LC=$(to_lower "$PREV_BIN_NAME")
            if [ "$PREV_LC" != "$BIN_NAME_LC" ] && [ "$PREV_LC" != "forge" ]; then
                if [ -f "$FORGE_HOME/bin/$PREV_BIN_NAME" ] || [ -L "$FORGE_HOME/bin/$PREV_BIN_NAME" ]; then
                    rm -f -- "$FORGE_HOME/bin/$PREV_BIN_NAME"
                fi
            fi
        fi
    fi
    # An archive without a manifest must not leave the previous release's.
    if [ -f "$STAGE/unpacked/manifest.json" ]; then
        mv -f "$STAGE/unpacked/manifest.json" "$FORGE_HOME/manifest.json"
    else
        rm -f "$FORGE_HOME/manifest.json"
    fi

    # Install the primary rustc toolchain the backend needs (stable 1.101.0 on
    # multi-toolchain releases; other bundled toolchains such as 1.100.1, 1.99.1 and
    # nightly are picked up automatically when present).
    TOOLCHAIN=$(sed -n 's/.*"rustc_toolchain": *"\([^"]*\)".*/\1/p' "$FORGE_HOME/manifest.json" 2>/dev/null || true)
    if [ -n "$TOOLCHAIN" ]; then
        if command -v rustup >/dev/null 2>&1; then
            say "installing the $TOOLCHAIN toolchain the backend needs (rustup)"
            # clippy and rustfmt: `forge clippy` and `forge fmt` run them.
            case "$TOOLCHAIN" in
                *nightly*)
                    rustup toolchain install "$TOOLCHAIN" --profile minimal --component rustc-dev --component llvm-tools --component rust-src --component clippy --component rustfmt >&2 \
                        || say "warning: rustup could not install $TOOLCHAIN"
                    ;;
                *)
                    rustup toolchain install "$TOOLCHAIN" --profile minimal --component llvm-tools --component clippy --component rustfmt >&2 \
                        || say "warning: rustup could not install $TOOLCHAIN"
                    ;;
            esac
        else
            say "warning: rustup not found; Forge needs the $TOOLCHAIN toolchain (https://rustup.rs)"
        fi
    fi

    umask 022
    export FORGE_HOME
    unset FORGE_BACKEND
    "$BIN_PATH" setup \
        || die "$BIN_NAME setup failed; run \`$BIN_PATH doctor\` for details"

    probe_forge_version() {
        cand=$1
        if command -v timeout >/dev/null 2>&1; then
            timeout 2 "$cand" --forge-version </dev/null >/dev/null 2>&1
            return $?
        elif command -v gtimeout >/dev/null 2>&1; then
            gtimeout 2 "$cand" --forge-version </dev/null >/dev/null 2>&1
            return $?
        fi
        "$cand" --forge-version </dev/null >/dev/null 2>&1 &
        probe_pid=$!
        (
            sleep 2 &
            sleep_pid=$!
            trap 'kill "$sleep_pid" 2>/dev/null || true; exit 0' TERM INT HUP
            wait "$sleep_pid" 2>/dev/null || true
            kill -TERM "$probe_pid" 2>/dev/null || true
            sleep 1
            kill -KILL "$probe_pid" 2>/dev/null || true
        ) </dev/null >/dev/null 2>&1 &
        watchdog_pid=$!
        rc=0
        wait "$probe_pid" 2>/dev/null || rc=$?
        kill "$watchdog_pid" 2>/dev/null || true
        wait "$watchdog_pid" 2>/dev/null || true
        return "$rc"
    }

    find_other_forge() {
        target_bin_dir=$(cd "$FORGE_HOME/bin" 2>/dev/null && pwd -P || printf '%s' "$FORGE_HOME/bin")
        rest="${PATH:-}"
        while [ -n "$rest" ]; do
            case "$rest" in
                *:*) dir=${rest%%:*}; rest=${rest#*:} ;;
                *) dir=$rest; rest="" ;;
            esac
            [ -n "$dir" ] || dir=.
            candidate="$dir/forge"
            [ -f "$candidate" ] && [ -x "$candidate" ] || continue
            cand_dir=$(cd "$dir" 2>/dev/null && pwd -P || printf '%s' "$dir")
            [ "$cand_dir" = "$target_bin_dir" ] && continue
            if probe_forge_version "$candidate"; then
                continue
            fi
            printf '%s\n' "$candidate"
            return 0
        done
        return 1
    }

    say "Forge $TAG is installed."
    if [ "$BIN_NAME" = "forge" ]; then
        if other_forge=$(find_other_forge); then
            say "note: another 'forge' binary was found on PATH ($other_forge)"
            say "  'rforge' is also installed in $FORGE_HOME/bin so you can use Forge without PATH conflicts."
            say "  To avoid placing 'forge' in $FORGE_HOME/bin at all, re-run with: --bin-name rforge"
        fi
    fi
    case ":${PATH:-}:" in
        *":$FORGE_HOME/bin:"*) ;;
        *)
            case "${SHELL:-}" in
                */fish) rc="$HOME/.config/fish/config.fish"; line="fish_add_path $FORGE_HOME/bin" ;;
                */zsh) rc="$HOME/.zshrc"; line="export PATH=\"$FORGE_HOME/bin:\$PATH\"" ;;
                *) rc="$HOME/.bashrc or $HOME/.profile"; line="export PATH=\"$FORGE_HOME/bin:\$PATH\"" ;;
            esac
            printf '\nAdd Forge to your PATH (in %s):\n\n    %s\n\n' "$rc" "$line"
            ;;
    esac
    if [ "$BIN_NAME" = "forge" ]; then
        printf "Then run \`forge doctor\` (or \`rforge doctor\`). Update later with \`forge self-update\`.\n"
    else
        printf "Then run \`%s doctor\`. Update later with \`%s self-update\`.\n" "$BIN_NAME" "$BIN_NAME"
    fi
}

main "$@"
