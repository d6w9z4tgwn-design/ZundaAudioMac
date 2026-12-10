#!/bin/zsh
set -eu
cd -- "${0:A:h}/.."
app="ZundaAudioMac.app"
mkdir -p "$app/Contents/MacOS"
cp scripts/Info.plist "$app/Contents/Info.plist"
swiftc -O scripts/Launcher.swift -o "$app/Contents/MacOS/ZundaAudioMac"
codesign --force --sign - "$app"
codesign --verify "$app"
print "$PWD/$app"
