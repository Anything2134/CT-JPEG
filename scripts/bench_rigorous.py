#!/usr/bin/env python3
"""
CT-JPEG Rigorous Optional Metrology Harness:
- Evaluates 3 CT-JPEG `--speed` tiers (`8`, `4`, `1` by default) + libjpeg-turbo, MozJPEG, Jpegli
- Measures true child process peak RSS KB, wall ms, and CPU (user+sys) ms via `/usr/bin/time`
- Supports strict CVVDP (`ct_strict_sdr` via `CVVDP_PATH=ci/cvvdp`, fallback `standard_fhd`)
- Optionally re-compresses Domain 5 lossy JPEGs and checks for generational anomalies
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_baselines as base  # noqa: E402


TIME_BIN = shutil.which("/usr/bin/time") or shutil.which("time")
TIME_MARKER = "__CT_TIME__:"


@dataclass
class RigorousEncoder:
    name: str
    binary: str
    kind: str  # "ct-jpeg", "turbo", "mozjpeg", "jpegli"
    speed: int | None = None


@dataclass
class RunTelemetry:
    wall_ms: float
    cpu_ms: float
    max_rss_kb: int


def run_timed_subprocess(cmd: list[str]) -> RunTelemetry:
    if TIME_BIN and Path(TIME_BIN).is_file():
        wrapped = [TIME_BIN, "-f", f"{TIME_MARKER}%M %e %U %S", *cmd]
        t0 = time.perf_counter_ns()
        proc = subprocess.run(wrapped, capture_output=True, text=True, check=False)
        wall_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        if proc.returncode != 0:
            raise RuntimeError(
                f"Command failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stderr.strip()}"
            )
        match = re.search(rf"{re.escape(TIME_MARKER)}(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", proc.stderr)
        if match:
            rss_kb = int(match.group(1))
            elapsed_ms = float(match.group(2)) * 1000.0
            cpu_ms = (float(match.group(3)) + float(match.group(4))) * 1000.0
            return RunTelemetry(
                wall_ms=elapsed_ms if elapsed_ms > 0.0 else wall_ms,
                cpu_ms=cpu_ms,
                max_rss_kb=rss_kb,
            )

    t0 = time.perf_counter_ns()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    _, status, rusage = os.wait4(proc.pid, 0)
    wall_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    if proc.stdout:
        proc.stdout.read()
        proc.stdout.close()
    err_b = proc.stderr.read() if proc.stderr else b""
    if proc.stderr:
        proc.stderr.close()
    exit_code = os.waitstatus_to_exitcode(status)
    proc.returncode = exit_code
    if exit_code != 0:
        raise RuntimeError(
            f"Command failed ({exit_code}): {' '.join(cmd)}\n"
            f"{err_b.decode('utf-8', errors='replace').strip()}"
        )
    cpu_ms = (rusage.ru_utime + rusage.ru_stime) * 1000.0
    return RunTelemetry(wall_ms=wall_ms, cpu_ms=cpu_ms, max_rss_kb=int(rusage.ru_maxrss))


def resolve_rigorous_encoders(speeds: list[int]) -> list[RigorousEncoder]:
    encoders: list[RigorousEncoder] = []
    ct_bin = os.environ.get("CT_JPEG_BIN", "target/release/ct-jpeg")
    ct_resolved = shutil.which(ct_bin) or (ct_bin if Path(ct_bin).is_file() else None)
    if ct_resolved:
        for spd in speeds:
            encoders.append(
                RigorousEncoder(
                    name=f"ct-jpeg-s{spd}",
                    binary=ct_resolved,
                    kind="ct-jpeg",
                    speed=spd,
                )
            )
    else:
        print(f"[warn] ct-jpeg binary not found ({ct_bin})", file=sys.stderr)

    for label, env_key, default_bin, kind in [
        ("libjpeg-turbo", "TURBO_CJPEG_BIN", "cjpeg", "turbo"),
        ("mozjpeg", "MOZJPEG_BIN", "mozcjpeg", "mozjpeg"),
        ("jpegli", "CJPEGLI_BIN", "cjpegli", "jpegli"),
    ]:
        hint = os.environ.get(env_key, default_bin)
        resolved = shutil.which(hint) or (hint if Path(hint).is_file() else None)
        if resolved:
            encoders.append(RigorousEncoder(name=label, binary=resolved, kind=kind))
        else:
            print(f"[warn] reference encoder not found: {label} ({hint})", file=sys.stderr)

    return encoders


class CvvdpEvaluator:
    def __init__(self, display_name: str = "ct_strict_sdr") -> None:
        import numpy as np  # type: ignore[import-not-found]
        import pycvvdp  # type: ignore[import-not-found]

        self._np = np
        self._pycvvdp = pycvvdp
        self.display_name = display_name
        cfg_file = (
            Path(__file__).resolve().parent.parent / "ci" / "cvvdp" / "display_models_ct.json"
        )
        config_paths: list[str] | None = None
        if cfg_file.is_file():
            try:
                custom_models = json.loads(cfg_file.read_text(encoding="utf-8"))
                if display_name in custom_models:
                    config_paths = [str(cfg_file)]
            except Exception as exc:
                print(f"[warn] failed to parse `{cfg_file}`: {exc}", file=sys.stderr)

        try:
            if config_paths is not None:
                self._metric = pycvvdp.cvvdp(
                    display_name=display_name,
                    config_paths=config_paths,
                )
            else:
                self._metric = pycvvdp.cvvdp(display_name=display_name)
        except Exception as exc:
            if display_name == "standard_fhd":
                raise
            print(
                f"[warn] CVVDP display `{display_name}` failed ({exc}); falling back to `standard_fhd`",
                file=sys.stderr,
            )
            self.display_name = "standard_fhd"
            self._metric = pycvvdp.cvvdp(display_name="standard_fhd")

    def _ensure_hwc_rgb(self, arr: Any) -> Any:
        if arr.ndim == 2:
            return self._np.stack([arr, arr, arr], axis=-1)
        if arr.ndim == 3 and arr.shape[2] == 1:
            return self._np.repeat(arr, 3, axis=2)
        if arr.ndim == 3 and arr.shape[2] == 4:
            return arr[:, :, :3]
        return arr

    def predict_jod(self, ref_img: Path, dist_img: Path, tmp_dir: Path) -> float | None:
        _ = tmp_dir
        from PIL import Image  # type: ignore[import-not-found]

        try:
            with Image.open(ref_img) as im_r:
                arr_ref = self._np.asarray(im_r.convert("RGB"), dtype=self._np.uint8)
            with Image.open(dist_img) as im_t:
                arr_test = self._np.asarray(im_t.convert("RGB"), dtype=self._np.uint8)
            arr_ref = self._ensure_hwc_rgb(arr_ref)
            arr_test = self._ensure_hwc_rgb(arr_test)
            jod, _stats = self._metric.predict(arr_test, arr_ref, dim_order="HWC")
            if hasattr(jod, "item"):
                return float(jod.item())
            return float(jod)
        except Exception as exc:
            print(f"[warn] cvvdp skipped for `{dist_img.name}`: {exc}", file=sys.stderr)
            return None


def encode_timed(
    enc: RigorousEncoder,
    ref_img: Path,
    src_ppm: Path,
    out_jpg: Path,
    quality: int,
) -> RunTelemetry:
    if enc.kind == "ct-jpeg":
        assert enc.speed is not None
        return run_timed_subprocess(
            [
                enc.binary,
                str(ref_img),
                "-q",
                str(quality),
                "--speed",
                str(enc.speed),
                "-o",
                str(out_jpg),
            ]
        )
    if enc.kind in ("turbo", "mozjpeg"):
        return run_timed_subprocess(
            [enc.binary, "-quality", str(quality), "-outfile", str(out_jpg), str(src_ppm)]
        )
    if enc.kind == "jpegli":
        return run_timed_subprocess([enc.binary, str(src_ppm), str(out_jpg), "-q", str(quality)])
    raise ValueError(f"Unknown encoder kind: {enc.kind}")


def main() -> int:
    parser = argparse.ArgumentParser(description="CT-JPEG Rigorous Corpus & CVVDP Benchmark")
    parser.add_argument("--manifest", default="ci/corpus_manifest.toml")
    parser.add_argument("--bench-bin", default="target/release/ct-jpeg-bench")
    parser.add_argument("--qualities", default="65,75,85,92")
    parser.add_argument("--speeds", default="8,4,1")
    parser.add_argument("--max-per-domain", type=int, default=0)
    parser.add_argument("--cvvdp-max-per-domain", type=int, default=4)
    parser.add_argument("--cvvdp-display", default="ct_strict_sdr")
    parser.add_argument("--disable-cvvdp", action="store_true")
    parser.add_argument("--include-reencode", action="store_true")
    parser.add_argument("--require-djpeg", action="store_true")
    parser.add_argument("--out-dir", default="bench_rigorous_out")
    args = parser.parse_args()

    bench_bin = shutil.which(args.bench_bin) or args.bench_bin
    if not Path(bench_bin).is_file() and not shutil.which(bench_bin):
        raise SystemExit(f"ct-jpeg-bench not found: {args.bench_bin}")

    vmaf_bin = shutil.which(os.environ.get("VMAF_BIN", "vmaf"))
    qualities = [int(x.strip()) for x in args.qualities.split(",") if x.strip()]
    speeds = [int(x.strip()) for x in args.speeds.split(",") if x.strip()]
    encoders = resolve_rigorous_encoders(speeds)
    if not encoders:
        raise SystemExit("No encoders found.")

    cvvdp_eval: CvvdpEvaluator | None = None
    if not args.disable_cvvdp:
        try:
            cvvdp_eval = CvvdpEvaluator(display_name=args.cvvdp_display)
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
        "speeds": speeds,
        "encoders": [e.name for e in encoders],
        "cvvdp_enabled": cvvdp_eval is not None,
        "cvvdp_display": active_display,
        "time_tool": TIME_BIN or "os.wait4",
        "include_reencode": args.include_reencode,
        "vmaf_cambi_enabled": bool(vmaf_bin),
        "domains": {},
    }

    md_lines = [
        "# CT-JPEG Rigorous Multi-Speed & CVVDP Metrology Report",
        "",
        f"- Qualities: `{qualities}`",
        f"- CT-JPEG speeds tested: `{speeds}`",
        f"- Encoders: `{[e.name for e in encoders]}`",
        f"- CVVDP (`{active_display}`) active: `{cvvdp_eval is not None}`",
        f"- Resource timer: `{TIME_BIN or 'os.wait4'}`",
        f"- Domain 5 re-compression enabled: `{args.include_reencode}`",
        "",
    ]

    with tempfile.TemporaryDirectory(prefix="ct_jpeg_rigorous_") as tmp_str:
        tmp_dir = Path(tmp_str)

        for domain in manifest.get("domains", []):
            dom_id = domain["id"]
            role = domain.get("role", "rd_benchmark")
            images = base.collect_domain_images(domain, 0)
            if not images:
                continue

            if role == "reencode_only" and not args.include_reencode:
                checked = 0
                for img in images:
                    if args.max_per_domain > 0 and checked >= args.max_per_domain:
                        break
                    ppm = tmp_dir / "d5.ppm"
                    proc = base.run_cmd([bench_bin, "export-ppm", str(img), str(ppm)], check=False)
                    if proc.returncode != 0:
                        continue
                    w, h = map(int, proc.stdout.split())
                    vcmd = [bench_bin, "verify", str(img), "--width", str(w), "--height", str(h)]
                    if args.require_djpeg:
                        vcmd.append("--require-djpeg")
                    base.run_cmd(vcmd)
                    checked += 1
                results["domains"][dom_id] = {"role": role, "verified_inputs": checked}
                md_lines.append(f"## `{dom_id}`\n- Verified `{checked}` Domain 5 inputs.\n")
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
                    f"[run] {dom_id} #{processed}: {img.name} ({w}x{h}) cvvdp={run_cvvdp_here}",
                    flush=True,
                )

                for enc in encoders:
                    for q in qualities:
                        out_jpg = tmp_dir / f"{enc.name}_q{q}.jpg"
                        tel = encode_timed(enc, ref_img, src_ppm, out_jpg, q)

                        vcmd = [
                            bench_bin,
                            "verify",
                            str(out_jpg),
                            "--width",
                            str(w),
                            "--height",
                            str(h),
                        ]
                        if args.require_djpeg:
                            vcmd.append("--require-djpeg")
                        base.run_cmd(vcmd)

                        cmp_out = base.run_cmd([bench_bin, "compare", str(ref_img), str(out_jpg)]).stdout
                        scores = json.loads(cmp_out)
                        cambi_vmaf = (
                            base.run_vmaf_cambi(vmaf_bin, bench_bin, ref_img, out_jpg, tmp_dir)
                            if vmaf_bin
                            else None
                        )
                        cvvdp_jod = (
                            cvvdp_eval.predict_jod(ref_img, out_jpg, tmp_dir)
                            if run_cvvdp_here and cvvdp_eval is not None
                            else None
                        )
                        size_bytes = out_jpg.stat().st_size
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
                                "orig_bytes": orig_bytes,
                                "size_ratio": size_ratio,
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
                            "mean_size_ratio": sum(r["size_ratio"] for r in qr) / n,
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

            anchor_name = "libjpeg-turbo" if "libjpeg-turbo" in curves else next(iter(curves))
            anchor_pts = curves[anchor_name]
            bd_summary: dict[str, Any] = {}
            for enc_name, pts in curves.items():
                if enc_name == anchor_name:
                    continue
                jod_pairs_a = [(p["mean_bpp"], p["mean_cvvdp_jod"]) for p in anchor_pts if p["mean_cvvdp_jod"] is not None]
                jod_pairs_b = [(p["mean_bpp"], p["mean_cvvdp_jod"]) for p in pts if p["mean_cvvdp_jod"] is not None]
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
                        base.bd_rate(jod_pairs_a, jod_pairs_b)
                        if len(jod_pairs_a) >= 2 and len(jod_pairs_b) >= 2
                        else None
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

    (out_dir / "rigorous_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (out_dir / "rigorous_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_dir / 'rigorous_results.json'} and {out_dir / 'rigorous_summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
