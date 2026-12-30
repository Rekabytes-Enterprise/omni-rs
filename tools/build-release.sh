#!/bin/sh
# Builds the files of a release into the folder given (default: target/release-files).
# It builds in an old Debian, so that the program also runs on older Linux versions.
set -eu
cd "$(dirname "$0")/.."
out=${1:-target/release-files}
mkdir -p "$out" target/debian
# With the older kind of path (RPATH), NVIDIA's library also finds its second file in lib.
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/src" -w /src \
    -e CARGO_HOME=/src/target/debian/cargo -e CARGO_TARGET_DIR=/src/target/debian \
    -e RUSTFLAGS='-C link-arg=-Wl,--disable-new-dtags,-rpath,$ORIGIN/../lib' \
    rust:1.93-bullseye cargo build --release --locked --features cuda
tar -czf "$out/omni-linux-x86_64.tar.gz" -C target/debian/release omni
(cd "$out" && sha256sum omni-linux-x86_64.tar.gz >omni-linux-x86_64.tar.gz.sha256)
cp install.sh "$out/"
ls -l "$out"
