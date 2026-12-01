#!/usr/bin/env bash
# Packages the release build of the CLI and the C library into dist/.
#   scripts/release/package.sh <version> <platform>     e.g. v0.1.0 windows-x64
set -euo pipefail
version=$1
platform=$2
name="camtensor-$version-$platform"
stage="dist/$name"
rel=target/release

rm -rf "$stage"
mkdir -p "$stage/lib" "$stage/include"
cp LICENSE NOTICE "$stage/"
cp crates/camtensor-capi/include/camtensor.h "$stage/include/"
sed -e "s/@VERSION@/$version/" -e "s/@PLATFORM@/$platform/" scripts/release/README.txt > "$stage/README.txt"

case "$platform" in
  windows-*)
    cp "$rel/camtensor.exe" "$stage/"
    cp "$rel/camtensor_c.dll" "$rel/camtensor_c.dll.lib" "$stage/lib/"
    if command -v 7z >/dev/null; then
      (cd dist && 7z a -tzip -mx=9 "$name.zip" "$name" >/dev/null)
    else
      ps=$(command -v pwsh || command -v powershell); (cd dist && "$ps" -NoProfile -Command "Compress-Archive -Path '$name' -DestinationPath '$name.zip'")
    fi
    echo "dist/$name.zip"
    ;;
  *)
    cp "$rel/camtensor" "$stage/"
    cp "$rel/libcamtensor_c.so" "$stage/lib/"
    strip "$stage/camtensor" "$stage/lib/libcamtensor_c.so"
    tar -C dist -czf "dist/$name.tar.gz" "$name"
    echo "dist/$name.tar.gz"
    ;;
esac
rm -rf "$stage"
