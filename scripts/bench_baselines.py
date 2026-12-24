#!/usr/bin/env python3
"""
CT-JPEG Phase 0+ Automated Benchmark, BD-Rate, CAMBI, and Conformance Orchestrator.
Zero third-party Python packages required (stdlib only).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any


QUALITIES_DEFAULT = [65, 75, 85, 92]


@dataclass
class EncoderTool:
    name: str
    binary: str
    kind: str  # "ct-jpeg", "turbo", "mozjpeg", "jpegli"


def resolve_tools(strict_tools: bool) -> list[EncoderTool]:
    candidates = [
        ("ct-jpeg", os.environ.get("CT_JPEG_BIN", "target/release/ct-jpeg"), "ct-jpeg"),
        ("libjpeg-turbo", os.environ.get("TURBO_CJPEG_BIN", "cjpeg"), "turbo"),
        ("mozjpeg", os.environ.get("MOZJPEG_BIN", "mozcjpeg"), "mozjpeg"),
        ("jpegli", os.environ.get("CJPEGLI_BIN", "cjpegli"), "jpegli"),
    ]
    found: list[EncoderTool] = []
    missing: list[str] = []
    for name, bin_hint, kind in candidates:
        resolved = shutil.which(bin_hint) or (bin_hint if Path(bin_hint).is_file() else None)
        if resolved:
            found.append(EncoderTool(name=name, binary=resolved, kind=kind))
        else:
            missing.append(f"{name} ({bin_hint})")

    if missing:
        msg = "Optional/reference encoders not found: " + ", ".join(missing)
        if strict_tools:
            raise RuntimeError(msg)
        print(f"[warn] {msg}", file=sys.stderr)
    return found


def run_cmd(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(cmd, text=True, capture_output=True, check=False)
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stderr.strip()}"
        )
    return proc


def prepare_reference(
    bench_bin: str,
    img_path: Path,
    ppm_path: Path,
    tmp_dir: Path,
) -> tuple[Path, int, int] | None:
    proc = run_cmd([bench_bin, "export-ppm", str(img_path), str(ppm_path)], check=False)
    if proc.returncode == 0:
        dims = proc.stdout.split()
        return img_path, int(dims[0]), int(dims[1])

    err_msg = proc.stderr.strip() or f"exit {proc.returncode}"
    try:
        from PIL import Image  # type: ignore[import-not-found]
    except ImportError:
        print(f"[warn] skipping `{img_path.name}`: {err_msg}", file=sys.stderr)
        return None

    norm_png = tmp_dir / f"norm_{img_path.stem}.png"
    try:
        with Image.open(img_path) as im:
            im.convert("RGB").save(norm_png, format="PNG")
    except Exception as exc:
        print(
            f"[warn] skipping `{img_path.name}` (rust: {err_msg}; PIL: {exc})",
            file=sys.stderr,
        )
        return None
    proc2 = run_cmd([bench_bin, "export-ppm", str(norm_png), str(ppm_path)], check=False)
    if proc2.returncode != 0:
        print(
            f"[warn] skipping `{img_path.name}` after PIL normalize: {proc2.stderr.strip()}",
            file=sys.stderr,
        )
        return None
    dims = proc2.stdout.split()
    print(f"[info] normalized legacy TIFF `{img_path.name}` -> RGB PNG", file=sys.stderr)
    return norm_png, int(dims[0]), int(dims[1])


def pchip_slopes(pts: list[tuple[float, float]]) -> list[float]:
    n = len(pts)
    if n < 2:
        return [0.0] * n
    h = [pts[i + 1][0] - pts[i][0] for i in range(n - 1)]
    delta = [(pts[i + 1][1] - pts[i][1]) / h[i] for i in range(n - 1)]
    d = [0.0] * n
    for i in range(1, n - 1):
        if delta[i - 1] * delta[i] > 0.0:
            w1 = 2.0 * h[i] + h[i - 1]
            w2 = h[i] + 2.0 * h[i - 1]
            d[i] = (w1 + w2) / (w1 / delta[i - 1] + w2 / delta[i])
    if n == 2:
        d[0] = delta[0]
        d[1] = delta[0]
        return d

    def endpoint(h0: float, h1: float, d0: float, d1: float) -> float:
        val = ((2.0 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
        if val * d0 <= 0.0:
            return 0.0
        if d0 * d1 <= 0.0 and abs(val) > 3.0 * abs(d0):
            return 3.0 * d0
        return val

    d[0] = endpoint(h[0], h[1], delta[0], delta[1])
    d[n - 1] = endpoint(h[n - 2], h[n - 3], delta[n - 2], delta[n - 3])
    return d


def integrate_pchip(pts: list[tuple[float, float]], low: float, high: float) -> float:
    gl_nodes = [
        -0.8611363115940526,
        -0.3399810435848563,
        0.3399810435848563,
        0.8611363115940526,
    ]
    gl_weights = [
        0.3478548451374538,
        0.6521451548625461,
        0.6521451548625461,
        0.3478548451374538,
    ]
    slopes = pchip_slopes(pts)
    total = 0.0
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        seg_low = max(low, x0)
        seg_high = min(high, x1)
        if not (seg_high > seg_low):
            continue
        h = x1 - x0
        d0 = slopes[i]
        d1 = slopes[i + 1]
        half = 0.5 * (seg_high - seg_low)
        mid = 0.5 * (seg_high + seg_low)
        for node, weight in zip(gl_nodes, gl_weights):
            x = mid + half * node
            t = (x - x0) / h
            t2 = t * t
            t3 = t2 * t
            h00 = 2.0 * t3 - 3.0 * t2 + 1.0
            h10 = t3 - 2.0 * t2 + t
            h01 = -2.0 * t3 + 3.0 * t2
            h11 = t3 - t2
            y = h00 * y0 + h10 * h * d0 + h01 * y1 + h11 * h * d1
            total += half * weight * y
    return total


def bd_rate(anchor: list[tuple[float, float]], test: list[tuple[float, float]]) -> float | None:
    def prep(pts: list[tuple[float, float]]) -> list[tuple[float, float]]:
        clean = [
            (m, math.log10(bpp))
            for bpp, m in pts
            if bpp > 0.0 and math.isfinite(bpp) and math.isfinite(m)
        ]
        clean.sort(key=lambda pair: pair[0])
        dedup: list[tuple[float, float]] = []
        for m, lr in clean:
            if not dedup or abs(m - dedup[-1][0]) > 1e-12:
                dedup.append((m, lr))
        return dedup

    a = prep(anchor)
    b = prep(test)
    if len(a) < 2 or len(b) < 2:
        return None
    low = max(a[0][0], b[0][0])
    high = min(a[-1][0], b[-1][0])
    if not (high > low):
        return None
    int_a = integrate_pchip(a, low, high)
    int_b = integrate_pchip(b, low, high)
    avg_diff = (int_b - int_a) / (high - low)
    return (10.0 ** avg_diff - 1.0) * 100.0


def run_vmaf_cambi(
    vmaf_bin: str,
    bench_bin: str,
    ref_img: Path,
    dist_img: Path,
    tmp_dir: Path,
) -> float | None:
    ref_y4m = tmp_dir / "ref.y4m"
    dist_y4m = tmp_dir / "dist.y4m"
    out_json = tmp_dir / "vmaf.json"
    run_cmd([bench_bin, "export-y4m", str(ref_img), str(ref_y4m)])
    run_cmd([bench_bin, "export-y4m", str(dist_img), str(dist_y4m)])
    proc = run_cmd(
        [
            vmaf_bin,
            "--reference",
            str(ref_y4m),
            "--distorted",
            str(dist_y4m),
            "--no_prediction",
            "--feature",
            "cambi",
            "--json",
            "--output",
            str(out_json),
        ],
        check=False,
    )
    if proc.returncode != 0:
        print(
            f"[warn] vmaf cambi skipped for `{ref_img.name}` (exit {proc.returncode}): "
            f"{proc.stderr.strip()}",
            file=sys.stderr,
        )
        return None
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    frames = payload.get("frames", [])
    if frames:
        metrics = frames[0].get("metrics", {})
        if "cambi" in metrics:
            return float(metrics["cambi"])
    pooled = payload.get("pooled_metrics", {})
    if "cambi" in pooled and "mean" in pooled["cambi"]:
        return float(pooled["cambi"]["mean"])
    return None


def encode_image(
    tool: EncoderTool,
    src_img: Path,
    src_ppm: Path,
    out_jpg: Path,
    quality: int,
) -> bool:
    if tool.kind == "ct-jpeg":
        proc = run_cmd(
            [tool.binary, str(src_img), "-q", str(quality), "-o", str(out_jpg)],
            check=False,
        )
        if proc.returncode != 0:
            if "not yet implemented" in proc.stderr:
                return False
            raise RuntimeError(f"ct-jpeg failed on {src_img}: {proc.stderr.strip()}")
        return True
    if tool.kind in ("turbo", "mozjpeg"):
        run_cmd([tool.binary, "-quality", str(quality), "-outfile", str(out_jpg), str(src_ppm)])
        return True
    if tool.kind == "jpegli":
        # cjpegli supports PPM directly across all input source formats (including TIFF)
        run_cmd([tool.binary, str(src_ppm), str(out_jpg), "-q", str(quality)])
        return True
    raise ValueError(f"Unknown encoder kind: {tool.kind}")


def collect_domain_images(domain: dict[str, Any], max_per_domain: int) -> list[Path]:
    dpath = Path(domain["dir"])
    if not dpath.is_dir():
        return []
    exts = {f".{e.lower().lstrip('.')}" for e in domain.get("extensions", ["png"])}
    files = sorted(
        p for p in dpath.iterdir() if p.is_file() and p.suffix.lower() in exts
    )
    if max_per_domain > 0:
        files = files[:max_per_domain]
    return files


def main() -> int:
    parser = argparse.ArgumentParser(description="CT-JPEG Automated Corpus Benchmark")
    parser.add_argument("--manifest", default="ci/corpus_manifest.toml")
    parser.add_argument("--bench-bin", default="target/release/ct-jpeg-bench")
    parser.add_argument("--qualities", default=",".join(map(str, QUALITIES_DEFAULT)))
    parser.add_argument("--max-per-domain", type=int, default=4)
    parser.add_argument("--out-dir", default="bench_out")
    parser.add_argument("--require-djpeg", action="store_true")
    parser.add_argument("--strict-tools", action="store_true")
    parser.add_argument(
        "--reencode-limit",
        type=int,
        default=2,
        help="Number of Domain 5 JPEGs to actually re-compress and check for anomalies (0 = verify only)",
    )
    args = parser.parse_args()

    bench_bin = shutil.which(args.bench_bin) or args.bench_bin
    if not Path(bench_bin).is_file() and not shutil.which(bench_bin):
        raise SystemExit(f"ct-jpeg-bench binary not found: {args.bench_bin}")

    vmaf_bin = shutil.which(os.environ.get("VMAF_BIN", "vmaf"))
    if not vmaf_bin:
        print("[warn] `vmaf` CLI not found; reporting Phase 0 cambi_proxy only.", file=sys.stderr)

    tools = resolve_tools(args.strict_tools)
    if not tools:
        raise SystemExit("No encoders found to benchmark.")

    qualities = [int(q.strip()) for q in args.qualities.split(",") if q.strip()]
    manifest = tomllib.loads(Path(args.manifest).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, Any] = {
        "manifest_version": manifest["corpus"]["version"],
        "qualities": qualities,
        "encoders": [t.name for t in tools],
        "vmaf_cambi_enabled": bool(vmaf_bin),
        "domains": {},
    }

    md_lines = [
        "# CT-JPEG Perceptual Benchmark Summary",
        "",
        f"- Qualities: `{qualities}`",
        f"- Active encoders: `{[t.name for t in tools]}`",
        f"- Official `libvmaf` CAMBI enabled: `{bool(vmaf_bin)}`",
        "",
    ]

    ct_implemented = True
    with tempfile.TemporaryDirectory(prefix="ct_jpeg_bench_") as tmp_str:
        tmp_dir = Path(tmp_str)

        for domain in manifest.get("domains", []):
            dom_id = domain["id"]
            role = domain.get("role", "rd_benchmark")
            images = collect_domain_images(domain, 0)
            if not images:
                print(f"[skip] {dom_id}: no images found in {domain['dir']}")
                continue

            if role == "reencode_only":
                checked = 0
                reencoded_rows: list[dict[str, Any]] = []
                anomalies: list[str] = []
                limit = args.reencode_limit
                for img in images:
                    if limit > 0 and checked >= limit:
                        break
                    if limit == 0 and args.max_per_domain > 0 and checked >= args.max_per_domain:
                        break
                    ppm = tmp_dir / "d5.ppm"
                    proc = run_cmd([bench_bin, "export-ppm", str(img), str(ppm)], check=False)
                    if proc.returncode != 0:
                        print(f"[warn] skipping Domain 5 `{img.name}`: {proc.stderr.strip()}", file=sys.stderr)
                        continue
                    dims = proc.stdout.split()
                    w, h = int(dims[0]), int(dims[1])
                    verify_cmd = [bench_bin, "verify", str(img), "--width", str(w), "--height", str(h)]
                    if args.require_djpeg:
                        verify_cmd.append("--require-djpeg")
                    run_cmd(verify_cmd)
                    checked += 1
                    if limit == 0:
                        continue
                    orig_bytes = img.stat().st_size
                    print(f"[reencode] {dom_id} #{checked}: {img.name} ({w}x{h}, orig={orig_bytes} B)", flush=True)
                    for tool in tools:
                        if tool.kind == "ct-jpeg" and not ct_implemented:
                            continue
                        for q in [75, 85]:
                            out_jpg = tmp_dir / f"re_{tool.kind}_q{q}.jpg"
                            ok = encode_image(tool, img, ppm, out_jpg, q)
                            if not ok:
                                ct_implemented = False
                                break
                            vcmd = [bench_bin, "verify", str(out_jpg), "--width", str(w), "--height", str(h)]
                            if args.require_djpeg:
                                vcmd.append("--require-djpeg")
                            run_cmd(vcmd)
                            cmp_out = run_cmd([bench_bin, "compare", str(img), str(out_jpg)]).stdout
                            scores = json.loads(cmp_out)
                            out_bytes = out_jpg.stat().st_size
                            ratio = out_bytes / max(orig_bytes, 1)
                            flagged = scores["butteraugli"] > 5.5 or ratio > 2.5
                            if flagged:
                                anomalies.append(
                                    f"{img.name} {tool.name} Q{q}: butteraugli={scores['butteraugli']:.3f}, ratio={ratio:.2f}x"
                                )
                            reencoded_rows.append(
                                {
                                    "image": img.name,
                                    "encoder": tool.name,
                                    "quality": q,
                                    "orig_bytes": orig_bytes,
                                    "out_bytes": out_bytes,
                                    "size_ratio": ratio,
                                    "butteraugli": scores["butteraugli"],
                                    "ssimulacra2": scores["ssimulacra2"],
                                    "mean_ciede2000": scores["mean_ciede2000"],
                                    "anomaly": flagged,
                                }
                            )
                results["domains"][dom_id] = {
                    "role": role,
                    "verified_inputs": checked,
                    "reencoded_samples": reencoded_rows,
                    "anomalies": anomalies,
                }
                md_lines.append(f"## `{dom_id}` (Domain 5 Re-encode Guard)")
                md_lines.append(f"- Verified & re-compressed `{checked}` JPEG input(s) (anomalies: `{len(anomalies)}`).")
                if reencoded_rows:
                    md_lines.append("| Image | Encoder | Q | Orig B | Out B | Ratio | Butteraugli | SSIMULACRA2 | CIEDE2000 | Flag |")
                    md_lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |")
                    for r in reencoded_rows:
                        flag_s = "ANOMALY" if r["anomaly"] else "OK"
                        md_lines.append(
                            f"| `{r['image']}` | `{r['encoder']}` | {r['quality']} | {r['orig_bytes']} | "
                            f"{r['out_bytes']} | {r['size_ratio']:.2f}x | {r['butteraugli']:.3f} | "
                            f"{r['ssimulacra2']:.2f} | {r['mean_ciede2000']:.3f} | {flag_s} |"
                        )
                md_lines.append("")
                continue

            dom_data: dict[str, list[dict[str, Any]]] = {t.name: [] for t in tools}
            processed = 0

            for img in images:
                if args.max_per_domain > 0 and processed >= args.max_per_domain:
                    break
                src_ppm = tmp_dir / "source.ppm"
                prep = prepare_reference(bench_bin, img, src_ppm, tmp_dir)
                if prep is None:
                    continue
                ref_img, w, h = prep
                pixels = w * h
                processed += 1
                print(f"[run] {dom_id} -> {img.name} ({w}x{h})", flush=True)

                for tool in tools:
                    if tool.kind == "ct-jpeg" and not ct_implemented:
                        continue
                    for q in qualities:
                        out_jpg = tmp_dir / f"{tool.kind}_q{q}.jpg"
                        ok = encode_image(tool, ref_img, src_ppm, out_jpg, q)
                        if not ok:
                            ct_implemented = False
                            print("[info] ct-jpeg encoder is in Phase 0 stub mode; logging reference baselines.", flush=True)
                            break

                        verify_cmd = [bench_bin, "verify", str(out_jpg), "--width", str(w), "--height", str(h)]
                        if args.require_djpeg:
                            verify_cmd.append("--require-djpeg")
                        run_cmd(verify_cmd)

                        cmp_out = run_cmd([bench_bin, "compare", str(ref_img), str(out_jpg)]).stdout
                        scores = json.loads(cmp_out)
                        cambi_vmaf = (
                            run_vmaf_cambi(vmaf_bin, bench_bin, ref_img, out_jpg, tmp_dir)
                            if vmaf_bin
                            else None
                        )
                        size_bytes = out_jpg.stat().st_size
                        bpp = (size_bytes * 8.0) / pixels

                        dom_data[tool.name].append(
                            {
                                "image": img.name,
                                "quality": q,
                                "bytes": size_bytes,
                                "bpp": bpp,
                                "butteraugli": scores["butteraugli"],
                                "ssimulacra2": scores["ssimulacra2"],
                                "mean_ciede2000": scores["mean_ciede2000"],
                                "cambi_proxy": scores["cambi_proxy_dist"],
                                "cambi_vmaf": cambi_vmaf,
                            }
                        )

            # Aggregate mean RD curve per quality across images in domain
            curves: dict[str, list[dict[str, Any]]] = {}
            for enc_name, rows in dom_data.items():
                if not rows:
                    continue
                pts = []
                for q in qualities:
                    q_rows = [r for r in rows if r["quality"] == q]
                    if not q_rows:
                        continue
                    n = len(q_rows)
                    cambi_vals = [r["cambi_vmaf"] for r in q_rows if r["cambi_vmaf"] is not None]
                    pts.append(
                        {
                            "quality": q,
                            "mean_bpp": sum(r["bpp"] for r in q_rows) / n,
                            "mean_butteraugli": sum(r["butteraugli"] for r in q_rows) / n,
                            "mean_ssimulacra2": sum(r["ssimulacra2"] for r in q_rows) / n,
                            "mean_ciede2000": sum(r["mean_ciede2000"] for r in q_rows) / n,
                            "mean_cambi_proxy": sum(r["cambi_proxy"] for r in q_rows) / n,
                            "mean_cambi_vmaf": (sum(cambi_vals) / len(cambi_vals)) if cambi_vals else None,
                        }
                    )
                curves[enc_name] = pts

            if not curves:
                print(f"[warn] {dom_id}: no valid decodable images processed")
                continue

            # Compute BD-rate against libjpeg-turbo (or mozjpeg if turbo missing)
            anchor_name = "libjpeg-turbo" if "libjpeg-turbo" in curves else next(iter(curves), None)
            bd_summary: dict[str, Any] = {}
            if anchor_name:
                anchor_pts = curves[anchor_name]
                for enc_name, pts in curves.items():
                    if enc_name == anchor_name:
                        continue
                    bd_summary[f"{enc_name}_vs_{anchor_name}"] = {
                        "bd_rate_ssimulacra2_pct": bd_rate(
                            [(p["mean_bpp"], p["mean_ssimulacra2"]) for p in anchor_pts],
                            [(p["mean_bpp"], p["mean_ssimulacra2"]) for p in pts],
                        ),
                        "bd_rate_butteraugli_pct": bd_rate(
                            [(p["mean_bpp"], p["mean_butteraugli"]) for p in anchor_pts],
                            [(p["mean_bpp"], p["mean_butteraugli"]) for p in pts],
                        ),
                        "bd_rate_ciede2000_pct": bd_rate(
                            [(p["mean_bpp"], p["mean_ciede2000"]) for p in anchor_pts],
                            [(p["mean_bpp"], p["mean_ciede2000"]) for p in pts],
                        ),
                    }

            results["domains"][dom_id] = {
                "role": role,
                "images_tested": processed,
                "curves": curves,
                "bd_rate": bd_summary,
                "raw_samples": dom_data,
            }

            md_lines.append(f"## `{dom_id}` ({processed} image(s))")
            md_lines.append("| Encoder | Q | BPP | Butteraugli | SSIMULACRA2 | CIEDE2000 | CAMBI (vmaf) | CAMBI proxy |")
            md_lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
            for enc_name, pts in curves.items():
                for p in pts:
                    cambi_s = f"{p['mean_cambi_vmaf']:.3f}" if p["mean_cambi_vmaf"] is not None else "n/a"
                    md_lines.append(
                        f"| `{enc_name}` | {p['quality']} | {p['mean_bpp']:.3f} | "
                        f"{p['mean_butteraugli']:.3f} | {p['mean_ssimulacra2']:.2f} | "
                        f"{p['mean_ciede2000']:.3f} | {cambi_s} | {p['mean_cambi_proxy']:.3f} |"
                    )
            if bd_summary:
                md_lines.append("")
                for comp, vals in bd_summary.items():
                    s2 = vals["bd_rate_ssimulacra2_pct"]
                    bu = vals["bd_rate_butteraugli_pct"]
                    de = vals["bd_rate_ciede2000_pct"]
                    md_lines.append(
                        f"- **BD-Rate `{comp}`**: "
                        f"SSIMULACRA2=`{s2:+.2f}%`" if s2 is not None else f"- **BD-Rate `{comp}`**: SSIMULACRA2=`n/a`",
                    )
                    if bu is not None:
                        md_lines[-1] += f", Butteraugli=`{bu:+.2f}%`"
                    if de is not None:
                        md_lines[-1] += f", CIEDE2000=`{de:+.2f}%`"
            md_lines.append("")

    (out_dir / "bench_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (out_dir / "summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_dir / 'bench_results.json'} and {out_dir / 'summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
