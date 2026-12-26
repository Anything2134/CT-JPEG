#!/usr/bin/env python3
"""
Fast forensic diagnostic isolating the XYB anomaly on Domain 2 (RAW) & Domain 4 (UI)
for both `ct-jpeg --colorspace xyb` and `cjpegli --xyb`.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any


CASES = [
    ("kodak_01", Path("ci/corpus/Kodak-Lossless-True-Color-Image-Suite(PhotoCD_PCD0992)/01.png"), [92]),
    ("raw_P1061136", Path("ci/corpus/_prepared/raw_16bit/P1061136.tif"), [92]),
    ("ui_aquatic", Path("ci/corpus/UI-images-yuv420_8bits-png/aquatic.png"), [92]),
    ("ui_border", Path("ci/corpus/UI-images-yuv420_8bits-png/contrast-theme-border.png"), [75, 85, 92]),
]


def run(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(cmd, text=True, capture_output=True, check=False)
    if check and proc.returncode != 0:
        raise RuntimeError(f"Failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stderr.strip()}")
    return proc


def fmt_path(p: dict[str, Any] | None) -> str:
    if not p:
        return "n/a"
    wp = p["worst_pixel"]
    return (
        f"bu={p['butteraugli']:.3f} s2={p['ssimulacra2']:.2f} "
        f"dE={p['mean_ciede2000']:.3f} p95={p['p95_ciede2000']:.3f} "
        f"worst@({wp['x']},{wp['y']}) ref={wp['ref_rgb']} xyb={wp['raw_xyb']} dec={wp['dec_rgb']}"
    )


def main() -> int:
    bench_bin = "target/release/ct-jpeg-bench"
    ct_bin = "target/release/ct-jpeg"
    cjpegli = shutil.which("cjpegli")
    jpgicc = shutil.which("jpgicc")
    if not cjpegli:
        raise SystemExit("cjpegli not found in PATH")

    out_dir = Path("diag_xyb_out")
    out_dir.mkdir(parents=True, exist_ok=True)
    all_reports: list[dict[str, Any]] = []
    md = ["# XYB Forensic Diagnostic Report", ""]

    with tempfile.TemporaryDirectory(prefix="diag_xyb_") as tmp_s:
        tmp = Path(tmp_s)
        for label, src_path, quals in CASES:
            if not src_path.is_file():
                md.append(f"## `{label}` — SKIPPED (missing `{src_path}`)\n")
                continue

            src_ppm = tmp / f"{label}.ppm"
            run([bench_bin, "export-ppm", str(src_path), str(src_ppm)])

            for q in quals:
                jobs = [
                    ("ct_xyb", [ct_bin, str(src_path), "--colorspace", "xyb", "-q", str(q), "--speed", "4", "-o"]),
                    ("jpegli_xyb", [cjpegli, str(src_ppm)]),
                ]
                for enc_name, base_cmd in jobs:
                    out_jpg = tmp / f"{label}_{enc_name}_q{q}.jpg"
                    if enc_name == "ct_xyb":
                        cmd = [*base_cmd, str(out_jpg)]
                    else:
                        cmd = [*base_cmd, str(out_jpg), "--xyb", "--chroma_subsampling=444", "-p", "2", "-q", str(q)]
                    run(cmd)

                    dcmd = [bench_bin, "diagnose-xyb", str(src_path), str(out_jpg)]
                    if jpgicc:
                        lcms_jpg = tmp / f"{label}_{enc_name}_q{q}_lcms.jpg"
                        lp = run([jpgicc, "-q", "100", str(out_jpg), str(lcms_jpg)], check=False)
                        if lp.returncode == 0 and lcms_jpg.is_file():
                            dcmd.extend(["--lcms-decoded", str(lcms_jpg)])

                    rep = json.loads(run(dcmd).stdout)
                    rep["case"] = label
                    rep["encoder"] = enc_name
                    rep["quality"] = q
                    all_reports.append(rep)

                    md.append(f"## `{label}` / `{enc_name}` / Q{q}")
                    md.append(
                        f"- ref: `{rep['dimensions']}` color=`{rep['ref_color_type']}` icc=`{rep['ref_icc_len']}`"
                    )
                    md.append(
                        f"- jpeg: `{rep['jpeg_bytes']} B` zune_cs=`{rep['zune_input_colorspace']}` "
                        f"markers=`{rep['markers']}`"
                    )
                    md.append(f"- icc: `{rep['icc']}`")
                    md.append(
                        f"- raw_xyb clip_0=`{rep['raw_xyb_clip_0']}` clip_255=`{rep['raw_xyb_clip_255']}`"
                    )
                    md.append(f"- zune_vs_djpeg_raw: `{rep['zune_vs_djpeg_raw']}`")
                    paths = rep["paths"]
                    for k in ["zune_moxcms_u8", "zune_moxcms_f32", "djpeg_moxcms_f32", "lcms2_jpgicc"]:
                        if k in paths:
                            md.append(f"- `{k}`: {fmt_path(paths[k])}")
                    if "moxcms_error" in paths:
                        md.append(f"- `moxcms_error`: `{paths['moxcms_error']}`")
                    md.append("")

    (out_dir / "diag_xyb.json").write_text(json.dumps(all_reports, indent=2), encoding="utf-8")
    (out_dir / "diag_xyb.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Wrote {out_dir / 'diag_xyb.md'} and {out_dir / 'diag_xyb.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
