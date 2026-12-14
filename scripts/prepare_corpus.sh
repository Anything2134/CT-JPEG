#!/usr/bin/env bash
set -euo pipefail

RAW_DIR="${1:-ci/corpus/RAW}"
OUT_DIR="${2:-ci/corpus/_prepared/raw_16bit}"

if ! command -v dcraw_emu >/dev/null 2>&1; then
  echo "dcraw_emu (libraw-bin) not found; skipping RAW preparation." >&2
  exit 0
fi

if [[ ! -d "$RAW_DIR" ]]; then
  echo "RAW directory not found: $RAW_DIR" >&2
  exit 0
fi

mkdir -p "$OUT_DIR"

shopt -s nullglob nocaseglob
count=0
for raw_file in "$RAW_DIR"/*.arw "$RAW_DIR"/*.dng; do
  base="$(basename "$raw_file")"
  stem="${base%.*}"
  # Safe normalized filename for cross-platform shell invocations
  safe_stem="$(printf '%s' "$stem" | tr -cs 'A-Za-z0-9._-' '_')"
  target="$OUT_DIR/${safe_stem}.tif"
  if [[ -f "$target" ]]; then
    continue
  fi
  echo "Developing 16-bit sRGB TIFF from: $base"
  # -6: 16-bit, -T: TIFF, -w: camera WB, -o 1: sRGB, -q 3: AHD demosaic, -W: no auto-brighten
  dcraw_emu -6 -T -w -o 1 -q 3 -W -Z "$target" "$raw_file" 2>/dev/null || {
    dcraw_emu -6 -T -w -o 1 -q 3 -W "$raw_file"
    mv "${raw_file}.tiff" "$target" 2>/dev/null || mv "${raw_file}.tif" "$target"
  }
  count=$((count + 1))
done

echo "Prepared $count RAW asset(s) in $OUT_DIR."
