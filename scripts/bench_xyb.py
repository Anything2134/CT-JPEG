#!/usr/bin/env python3
"""
CT-JPEG Exclusive XYB Metrology Benchmark:
- Compares ONLY:
  1. `ct-jpeg --colorspace xyb` (3 speeds: 8, 4, 1)
  2. `cjpegli --xyb --chroma_subsampling=444` (3 progressive levels: 0, 1, 2)
  3. `cjxl` (libjxl, 3 efforts: 3, 7, 9)
- Decodes XYB JPEGs via `ct-jpeg-bench decode-srgb` (moxcms ICC -> sRGB) and JXL via `djxl`
- Captures exact bytes, bpp, wall ms, CPU ms, true child peak RSS KB, Butteraugli,
  SSIMULACRA2, CIEDE2000, strict CVVDP (JOD), and CAMBI (vmaf + proxy)
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_baselines as base  # noqa: E402
import bench_rigorous as rig  # noqa: E402


@dataclass
class XybEncoder:
    name: str
    binary: str
    kind: str  # "ct-xyb", "jpegli-xyb", "jxl"
    tier: int


def resolve_xyb_encoders(
    ct_speeds: list[int],
    jpegli_progs: list[int],
    jxl_efforts: list[int],
) -> list[XybEncoder]:
    out: list[XybEncoder] = []

    ct_bin = os.environ.get("CT_JPEG_BIN", "target/release/ct-jpeg")
    ct_res = shutil.which(ct_bin) or (ct_bin if Path(ct_bin).is_file() else None)
    if ct_res:
        for spd in ct_speeds:
            out.append(XybEncoder(name=f"ct-jpeg-xyb-s{spd}", binary=ct_res, kind="ct-xyb", tier=spd))
    else:
        print(f"[warn] ct-jpeg binary not found ({ct_bin})", file=sys.stderr)

    jl_bin = os.environ.get("CJPEGLI_BIN", "cjpegli")
    jl_res = shutil.which(jl_bin) or (jl_bin if Path(jl_bin).is_file() else None)
    if jl_res:
        for p in jpegli_progs:
            out.append(
                XybEncoder(name=f"jpegli-xyb-p{p}", binary=jl_res, kind="jpegli-xyb", tier=p)
            )
    else:
        print(f"[warn] cjpegli binary not found ({jl_bin})", file=sys.stderr)

    jxl_bin = os.environ.get("CJXL_BIN", "cjxl")
    jxl_res = shutil.which(jxl_bin) or (jxl_bin if Path(jxl_bin).is_file() else None)
    if jxl_res:
        for eff in jxl_efforts:
            out.append(XybEncoder(name=f"cjxl-e{eff}", binary=jxl_res, kind="jxl", tier=eff))
    else:
        print(f"[warn] cjxl binary not found ({jxl_bin})", file=sys.stderr)

    return out


def encode_xyb_timed(
    enc: XybEncoder,
    ref_img: Path,
    src_ppm: Path,
    out_file: Path,
    quality: int,
) -> rig.RunTelemetry:
    if enc.kind == "ct-xyb":
        return rig.run_timed_subprocess(
            [
                enc.binary,
                str(ref_img),
                "--colorspace",
                "xyb",
                "-q",
                str(quality),
                "--speed",
                str(enc.tier),
                "-o",
                str(out_file),
            ]
        )
    if enc.kind == "jpegli-xyb":
        # Pass --chroma_subsampling=444 alongside --xyb per google/jpegli#122
        return rig.run_timed_subprocess(
            [
                enc.binary,
                str(src_ppm),
                str(out_file),
                "--xyb",
                "--chroma_subsampling=444",
                "-p",
                str(enc.tier),
                "-q",
                str(quality),
            ]
        )
    if enc.kind == "jxl":
        # Feed decoded PPM so Domain 5 performs lossy JXL re-encoding instead of lossless repack
        return rig.run_timed_subprocess(
            [enc.binary, str(src_ppm), str(out_file), "-q", str(quality), "-e", str(enc.tier)]
        )
    raise ValueError(f"Unknown XYB encoder kind: {enc.kind}")


def main() -> int:
    parser = argparse.ArgumentParser(description="CT-JPEG Exclusive XYB vs Jpegli vs JXL Benchmark")
    parser.add_argument("--manifest", default="ci/corpus_manifest.toml")
    parser.add_argument("--bench-bin", default="target/release/ct-jpeg-bench")
    parser.add_argument("--qualities", default="65,75,85,92")
    parser.add_argument("--ct-speeds", default="8,4,1")
    parser.add_argument("--jpegli-progs", default="0,1,2")
    parser.add_argument("--jxl-efforts", default="3,7,9")
    parser.add_argument("--max-per-domain", type=int, default=4)
    parser.add_argument("--cvvdp-max-per-domain", type=int, default=4)
    parser.add_argument("--cvvdp-display", default="ct_strict_sdr")
    parser.add_argument("--disable-cvvdp", action="store_true")
    parser.add_argument("--include-reencode", action="store_true")
    parser.add_argument("--require-djpeg", action="store_true")
    parser.add_argument("--out-dir", default="bench_xyb_out")
    args = parser.parse_args()

    bench_bin = shutil.which(args.bench_bin) or args.bench_bin
    if not Path(bench_bin).is_file() and not shutil.which(bench_bin):
        raise SystemExit(f"ct-jpeg-bench not found: {args.bench_bin}")

    djxl_bin = shutil.which(os.environ.get("DJXL_BIN", "djxl"))
    vmaf_bin = shutil.which(os.environ.get("VMAF_BIN", "vmaf"))

    qualities = [int(x.strip()) for x in args.qualities.split(",") if x.strip()]
    ct_speeds = [int(x.strip()) for x in args.ct_speeds.split(",") if x.strip()]
    jpegli_progs = [int(x.strip()) for x in args.jpegli_progs.split(",") if x.strip()]
    jxl_efforts = [int(x.strip()) for x in args.jxl_efforts.split(",") if x.strip()]

    encoders = resolve_xyb_encoders(ct_speeds, jpegli_progs, jxl_efforts)
    if not encoders:
        raise SystemExit("No XYB/JXL encoders found.")

    if any(e.kind == "jxl" for e in encoders) and not djxl_bin:
        print("[warn] djxl not found; excluding cjxl from run.", file=sys.stderr)
        encoders = [e for e in encoders if e.kind != "jxl"]

    cvvdp_eval: rig.CvvdpEvaluator | None = None
    if not args.disable_cvvdp:
        try:
            cvvdp_eval = rig.CvvdpEvaluator(display_name=args.cvvdp_display)
            print(f"[info] CVVDP initialized (display={cvvdp_eval.display_name})", flush=True)
        except Exception as exc:
            print(f"[warn] pycvvdp unavailable ({exc}); skipping CVVDP JOD.", file=sys.stderr)

    manifest = tomllib.loads(Path(args.manifest).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    active_display = cvvdp_eval.display_name if cvvdp_eval is not None else args.cvvdp_display

    results: dict[str, Any] = {
        "manifest_version": manifest["corpus"]["version"],
        "qualities": qualities,
        "encoders": [e.name for e in encoders],
        "cvvdp_enabled": cvvdp_eval is not None,
        "cvvdp_display": active_display,
        "time_tool": rig.TIME_BIN or "os.wait4",
        "include_reencode": args.include_reencode,
        "domains": {},
    }

    md_lines = [
        "# CT-JPEG Exclusive XYB Comparison (vs Jpegli `--xyb` & JXL)",
        "",
        f"- Qualities: `{qualities}`",
        f"- Encoders: `{[e.name for e in encoders]}`",
        f"- CVVDP (`{active_display}`) active: `{cvvdp_eval is not None}`",
        f"- Resource timer: `{rig.TIME_BIN or 'os.wait4'}`",
        f"- Note: `jpegli` runs `--xyb --chroma_subsampling=444 -p {{0,1,2}}` (progressive tiers); both XYB JPEGs are ICC-decoded via `moxcms` before scoring.",
        "",
    ]

    with tempfile.TemporaryDirectory(prefix="ct_jpeg_xyb_") as tmp_str:
        tmp_dir = Path(tmp_str)

        for domain in manifest.get("domains", []):
            dom_id = domain["id"]
            role = domain.get("role", "rd_benchmark")
            if role == "reencode_only" and not args.include_reencode:
                continue
            images = base.collect_domain_images(domain, 0)
            if not images:
                continue

            dom_data: dict[str, list[dict[str, Any]]] = {e.name: [] for e in encoders}
            anomalies: list[str] = []
            processed = 0

            for img in images:
                if args.max_per_domain > 0 and processed >= args.max_per_domain:
                    break
                src_ppm = tmp_dir / "source.ppm"
                prep = base.prepare_reference(bench_bin, img, src_ppm, tmp_dir)
                if prep is None:
                    continue
                ref_img, w, h = prep
                pixels = w * h
                orig_bytes = img.stat().st_size
                processed += 1
                run_cvvdp_here = cvvdp_eval is not None and (
                    args.cvvdp_max_per_domain == 0 or processed <= args.cvvdp_max_per_domain
                )
                print(
                    f"[xyb] {dom_id} #{processed}: {img.name} ({w}x{h}) cvvdp={run_cvvdp_here}",
                    flush=True,
                )

                for enc in encoders:
                    for q in qualities:
                        ext = ".jxl" if enc.kind == "jxl" else ".jpg"
                        encoded = tmp_dir / f"{enc.name}_q{q}{ext}"
                        dec_png = tmp_dir / f"{enc.name}_q{q}_srgb.png"
                        tel = encode_xyb_timed(enc, ref_img, src_ppm, encoded, q)

                        if enc.kind == "jxl":
                            assert djxl_bin is not None
                            base.run_cmd([djxl_bin, str(encoded), str(dec_png)])
                        else:
                            vcmd = [
                                bench_bin,
                                "verify",
                                str(encoded),
                                "--width",
                                str(w),
                                "--height",
                                str(h),
                            ]
                            if args.require_djpeg:
                                vcmd.append("--require-djpeg")
                            base.run_cmd(vcmd)
                            base.run_cmd([bench_bin, "decode-srgb", str(encoded), str(dec_png)])

                        cmp_out = base.run_cmd([bench_bin, "compare", str(ref_img), str(dec_png)]).stdout
                        scores = json.loads(cmp_out)
                        cambi_vmaf = (
                            base.run_vmaf_cambi(vmaf_bin, bench_bin, ref_img, dec_png, tmp_dir)
                            if vmaf_bin
                            else None
                        )
                        cvvdp_jod = (
                            cvvdp_eval.predict_jod(ref_img, dec_png, tmp_dir)
                            if run_cvvdp_here and cvvdp_eval is not None
                            else None
                        )
                        size_bytes = encoded.stat().st_size
                        bpp = (size_bytes * 8.0) / pixels
                        size_ratio = size_bytes / max(orig_bytes, 1)
                        if role == "reencode_only" and (scores["butteraugli"] > 5.5 or size_ratio > 2.5):
                            anomalies.append(
                                f"{img.name} {enc.name} Q{q}: butteraugli={scores['butteraugli']:.3f}, ratio={size_ratio:.2f}x"
                            )

                        dom_data[enc.name].append(
                            {
                                "image": img.name,
                                "width": w,
                                "height": h,
                                "quality": q,
                                "bytes": size_bytes,
                                "bpp": bpp,
                                "wall_ms": tel.wall_ms,
                                "cpu_ms": tel.cpu_ms,
                                "max_rss_kb": tel.max_rss_kb,
                                "butteraugli": scores["butteraugli"],
                                "ssimulacra2": scores["ssimulacra2"],
                                "mean_ciede2000": scores["mean_ciede2000"],
                                "cambi_proxy": scores["cambi_proxy_dist"],
                                "cambi_vmaf": cambi_vmaf,
                                "cvvdp_jod": cvvdp_jod,
                            }
                        )

            curves: dict[str, list[dict[str, Any]]] = {}
            for enc_name, rows in dom_data.items():
                if not rows:
                    continue
                pts = []
                for q in qualities:
                    qr = [r for r in rows if r["quality"] == q]
                    if not qr:
                        continue
                    n = len(qr)
                    cambi_vals = [r["cambi_vmaf"] for r in qr if r["cambi_vmaf"] is not None]
                    jod_vals = [r["cvvdp_jod"] for r in qr if r["cvvdp_jod"] is not None]
                    pts.append(
                        {
                            "quality": q,
                            "mean_bytes": sum(r["bytes"] for r in qr) / n,
                            "mean_bpp": sum(r["bpp"] for r in qr) / n,
                            "mean_wall_ms": sum(r["wall_ms"] for r in qr) / n,
                            "mean_cpu_ms": sum(r["cpu_ms"] for r in qr) / n,
                            "peak_rss_kb": max(r["max_rss_kb"] for r in qr),
                            "mean_butteraugli": sum(r["butteraugli"] for r in qr) / n,
                            "mean_ssimulacra2": sum(r["ssimulacra2"] for r in qr) / n,
                            "mean_ciede2000": sum(r["mean_ciede2000"] for r in qr) / n,
                            "mean_cambi_proxy": sum(r["cambi_proxy"] for r in qr) / n,
                            "mean_cambi_vmaf": (sum(cambi_vals) / len(cambi_vals)) if cambi_vals else None,
                            "mean_cvvdp_jod": (sum(jod_vals) / len(jod_vals)) if jod_vals else None,
                        }
                    )
                curves[enc_name] = pts

            if not curves:
                continue

            # Anchor BD-rate against jpegli-xyb-p2 (fallback to first jpegli curve or first curve)
            anchor_name = (
                "jpegli-xyb-p2"
                if "jpegli-xyb-p2" in curves
                else next((k for k in curves if k.startswith("jpegli-xyb")), next(iter(curves)))
            )
            anchor_pts = curves[anchor_name]
            bd_summary: dict[str, Any] = {}
            for enc_name, pts in curves.items():
                if enc_name == anchor_name:
                    continue
                jod_a = [(p["mean_bpp"], p["mean_cvvdp_jod"]) for p in anchor_pts if p["mean_cvvdp_jod"] is not None]
                jod_b = [(p["mean_bpp"], p["mean_cvvdp_jod"]) for p in pts if p["mean_cvvdp_jod"] is not None]
                bd_summary[f"{enc_name}_vs_{anchor_name}"] = {
                    "bd_rate_ssimulacra2_pct": base.bd_rate(
                        [(p["mean_bpp"], p["mean_ssimulacra2"]) for p in anchor_pts],
                        [(p["mean_bpp"], p["mean_ssimulacra2"]) for p in pts],
                    ),
                    "bd_rate_butteraugli_pct": base.bd_rate(
                        [(p["mean_bpp"], p["mean_butteraugli"]) for p in anchor_pts],
                        [(p["mean_bpp"], p["mean_butteraugli"]) for p in pts],
                    ),
                    "bd_rate_ciede2000_pct": base.bd_rate(
                        [(p["mean_bpp"], p["mean_ciede2000"]) for p in anchor_pts],
                        [(p["mean_bpp"], p["mean_ciede2000"]) for p in pts],
                    ),
                    "bd_rate_cvvdp_jod_pct": (
                        base.bd_rate(jod_a, jod_b) if len(jod_a) >= 2 and len(jod_b) >= 2 else None
                    ),
                }

            results["domains"][dom_id] = {
                "role": role,
                "images_tested": processed,
                "anomalies": anomalies,
                "curves": curves,
                "bd_rate": bd_summary,
                "raw_samples": dom_data,
            }

            md_lines.append(f"## `{dom_id}` ({processed} image(s))")
            if role == "reencode_only":
                md_lines.append(f"- Generational anomalies detected: `{len(anomalies)}`")
                for line in anomalies[:10]:
                    md_lines.append(f"  - `{line}`")
            md_lines.append(
                "| Encoder | Q | Bytes | BPP | Wall (ms) | CPU (ms) | RSS (KB) | Butteraugli | SSIMULACRA2 | CIEDE2000 | CVVDP (JOD) | CAMBI |"
            )
            md_lines.append(
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
            )
            for enc_name, pts in curves.items():
                for p in pts:
                    jod_s = f"{p['mean_cvvdp_jod']:.3f}" if p["mean_cvvdp_jod"] is not None else "n/a"
                    cambi_s = f"{p['mean_cambi_vmaf']:.3f}" if p["mean_cambi_vmaf"] is not None else "n/a"
                    md_lines.append(
                        f"| `{enc_name}` | {p['quality']} | {p['mean_bytes']:.0f} | {p['mean_bpp']:.3f} | "
                        f"{p['mean_wall_ms']:.1f} | {p['mean_cpu_ms']:.1f} | {p['peak_rss_kb']} | "
                        f"{p['mean_butteraugli']:.3f} | {p['mean_ssimulacra2']:.2f} | "
                        f"{p['mean_ciede2000']:.3f} | {jod_s} | {cambi_s} |"
                    )
            md_lines.append("")
            for comp, vals in bd_summary.items():
                parts = []
                for label, key in [
                    ("SSIMULACRA2", "bd_rate_ssimulacra2_pct"),
                    ("Butteraugli", "bd_rate_butteraugli_pct"),
                    ("CIEDE2000", "bd_rate_ciede2000_pct"),
                    ("CVVDP", "bd_rate_cvvdp_jod_pct"),
                ]:
                    v = vals[key]
                    if v is not None:
                        parts.append(f"{label}=`{v:+.2f}%`")
                if parts:
                    md_lines.append(f"- **BD-Rate `{comp}`**: " + ", ".join(parts))
            md_lines.append("")

    (out_dir / "xyb_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (out_dir / "xyb_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_dir / 'xyb_results.json'} and {out_dir / 'xyb_summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
