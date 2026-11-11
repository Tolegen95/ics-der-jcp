#!/usr/bin/env bash
# Download the frozen MITRE ATT&CK for ICS release 19.2 used in the article and verify its SHA-256.
set -euo pipefail
cd "$(dirname "$0")/.."
URL="https://raw.githubusercontent.com/mitre-attack/attack-stix-data/master/ics-attack/ics-attack-19.2.json"
SHA="08b83d2cea6b6d6752468ef0e62e2ab2a53c9443ef72c439ecccb07ab9e89da9"
mkdir -p data/raw/kb_sources
curl -fsSL -o data/raw/kb_sources/ics-attack.json "$URL"
echo "$SHA  data/raw/kb_sources/ics-attack.json" | shasum -a 256 -c -
