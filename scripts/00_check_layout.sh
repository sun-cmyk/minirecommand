#!/usr/bin/env bash
set -euo pipefail

ROOT="/root/autodl-tmp/minionerec1"
CODE="$ROOT/MiniOneRec_sports_sft"
RAW="$ROOT/data"

echo "ROOT=$ROOT"
echo "CODE=$CODE"
echo "RAW=$RAW"

test -d "$CODE"
test -f "$RAW/Sports_and_Outdoors.json"
test -f "$RAW/meta_Sports_and_Outdoors.json"

ls -lh "$RAW/Sports_and_Outdoors.json" "$RAW/meta_Sports_and_Outdoors.json"
find "$CODE" -maxdepth 2 -type f | sort | sed -n '1,120p'
