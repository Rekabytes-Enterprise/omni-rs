#!/bin/sh
# Installs Omni for this user, without sudo. Run it again to update.
#   curl -fsSL https://github.com/Rekabytes-Enterprise/omni-rs/releases/latest/download/install.sh | sh
# For one version, add it at the end: ... | sh -s -- v0.1.0
# To remove Omni and its model: rm -r ~/.local/share/omni ~/.config/omni ~/.local/bin/omni
set -eu

RELEASES=${OMNI_RELEASES:-https://github.com/Rekabytes-Enterprise/omni-rs/releases}
# NVIDIA's compiler for the card's programs. Omni was tested with this version.
NVRTC=cuda_nvrtc-linux-x86_64-12.4.127-archive
NVRTC_SHA=b5e7a984fcf05d3123684d7926e595306d31fbf99f9b19e9a0d268a02fc75827

die() {
    echo "Omni wasn't installed: $1" >&2
    exit 1
}

# get URL FILE SHA256
get() {
    curl -fL --retry 3 --progress-bar -o "$2" "$1" || die "couldn't download $1"
    [ "$(sha256sum <"$2")" = "$3  -" ] || die "the download $1 is damaged. Try again."
}

main() {
    [ "$(uname -sm)" = "Linux x86_64" ] || die "it only works on 64-bit Linux PCs (this is $(uname -sm))."
    for tool in curl tar xz sha256sum; do
        command -v $tool >/dev/null || die "it needs the program '$tool'. Install that first."
    done
    app=$HOME/.local/share/omni
    link=$HOME/.local/bin/omni
    if [ -e "$link" ] && [ "$(readlink "$link")" != "$app/bin/omni" ]; then
        die "$link is already there and belongs to something else."
    fi
    if [ -n "${1:-}" ]; then from=$RELEASES/download/$1; else from=$RELEASES/latest/download; fi

    tmp=$(mktemp -d)
    trap 'rm -rf "$tmp"' EXIT
    mkdir -p "$app/bin" "$app/lib" "$HOME/.local/bin"

    echo "Downloading Omni"
    sum=$(curl -fsSL "$from/omni-linux-x86_64.tar.gz.sha256") || die "couldn't find a release at $from"
    get "$from/omni-linux-x86_64.tar.gz" "$tmp/omni.tar.gz" "${sum%% *}"
    tar -xzf "$tmp/omni.tar.gz" -C "$tmp"
    "$tmp/omni" --version >/dev/null || die "the program doesn't run on this Linux version."

    if [ ! -e "$app/lib/$NVRTC" ]; then
        echo "Downloading NVIDIA's compiler library"
        get "https://developer.download.nvidia.com/compute/cuda/redist/cuda_nvrtc/linux-x86_64/$NVRTC.tar.xz" "$tmp/nvrtc.tar.xz" "$NVRTC_SHA"
        tar -xJf "$tmp/nvrtc.tar.xz" -C "$tmp"
        cp -P "$tmp/$NVRTC"/lib/libnvrtc*.so* "$app/lib/"
        cp "$tmp/$NVRTC/LICENSE" "$app/lib/$NVRTC"
    fi

    # A server that is running keeps the old program until it stops.
    cp "$tmp/omni" "$app/bin/omni.new"
    mv "$app/bin/omni.new" "$app/bin/omni"
    ln -sfn "$app/bin/omni" "$link"

    echo
    echo "Installed $("$link" --version)."
    case ":$PATH:" in
        *":$HOME/.local/bin:"*) omni=omni ;;
        *) omni=$link ;;
    esac
    if [ -e "$HOME/.config/omni/config.json" ]; then
        echo "If Omni is running, stop it and start it again: $omni start"
    else
        echo "Next, download the model (35 GB): $omni setup"
    fi
}

main "$@"
