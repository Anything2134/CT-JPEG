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
  safe_stem="$(printf '%s' "$stem" | tr -cs 'A-Za-z0-9._-' '_')"
  target="$OUT_DIR/${safe_stem}.tif"
  if [[ -f "$target" ]]; then
    continue
  fi
  echo "Developing 16-bit half-size sRGB TIFF from: $base"
  # -6: 16-bit, -T: TIFF, -w: camera WB, -o 1: sRGB, -h: half-size RGGB, -W: no auto-brighten, -Z -: stdout
  if dcraw_emu -6 -T -w -o 1 -h -W -Z - "$raw_file" > "${target}.tmp"; then
    mv "${target}.tmp" "$target"
    count=$((count + 1))
  else
    rm -f "${target}.tmp"
    echo "warn: failed to decode $base" >&2
  fi
done

echo "Prepared $count RAW asset(s) in $OUT_DIR."
