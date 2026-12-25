#!/bin/bash
# Builds "dist/Saaf Mic.app". Needs only the Xcode command line tools.
set -euo pipefail
cd "$(dirname "$0")/.."
swift build -c release --product SaafMic
APP="dist/Saaf Mic.app"
rm -rf "$APP"; mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp .build/release/SaafMic "$APP/Contents/MacOS/"
cp Resources/Info.plist "$APP/Contents/"
cp -R Resources/DeepFilterNet3Stream.mlmodelc Resources/THIRD-PARTY.txt "$APP/Contents/Resources/"
ICON="$(mktemp -d)/AppIcon.iconset"; mkdir "$ICON"
swift scripts/make-icon.swift "$ICON"
iconutil -c icns "$ICON" -o "$APP/Contents/Resources/AppIcon.icns"
codesign --force --sign - "$APP"
echo "Built $APP"
