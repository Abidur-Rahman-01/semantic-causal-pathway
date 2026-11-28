"""Sensitivity of R1/R4 to the probe L2 grid (descriptive; the pre-registered grid stays primary).

    .venv/Scripts/python.exe -u scripts/om_sensitivity.py --model llava [--resident-gib 0 --chunk-tokens 100000]

For every probe of the model's earlier configuration whose dev-selected L2 lies at the lower edge of the
pre-registered grid, refit it with the grid extended by two decades (1e-2 ... 1e-6, warm-started along the path)
into probes_l2ext/; probes not at the edge are copied unchanged. Then rerun om_analyze on probes_l2ext and write
outputs/omission/<model>/analysis_l2ext.json.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

EXTENDED = ["1e-2", "1e-3", "1e-4", "1e-5", "1e-6"]


def main():
    from om_probes import L2S
    from fcct.om_views import EARLIER
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--resident-gib", default=None)
    parser.add_argument("--chunk-tokens", default=None)
    args = parser.parse_args()
    config = EARLIER[args.model]
    base = ROOT / "outputs/omission" / args.model / config
    src, dst = base / "probes", base / "probes_l2ext"
    dst.mkdir(exist_ok=True)
    extra = []
    if args.resident_gib is not None:
        extra += ["--resident-gib", str(args.resident_gib)]
    if args.chunk_tokens is not None:
        extra += ["--chunk-tokens", str(args.chunk_tokens)]
    refit = []
    for meta_path in sorted(src.glob("*.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta["l2"] == min(L2S):
            refit.append((meta["stage"], meta["supervision"]))
        elif not (dst / meta_path.name).exists():
            for suffix in (".json", ".npz"):
                shutil.copy2(meta_path.with_suffix(suffix), dst / meta_path.with_suffix(suffix).name)
    print(f"[{args.model}] probes at the L2 edge: {refit or 'none'}", flush=True)
    for stage, supervision in refit:
        subprocess.run([sys.executable, "-u", str(ROOT / "scripts/om_probes.py"), "--model", args.model, "--config", config,
                        "--stages", stage, "--supervisions", supervision, "--l2s", *EXTENDED,
                        "--out-name", "probes_l2ext", *extra], check=True)
    subprocess.run([sys.executable, "-u", str(ROOT / "scripts/om_analyze.py"), "--model", args.model,
                    "--probe-dir", "probes_l2ext", "--out", str(ROOT / "outputs/omission" / args.model / "analysis_l2ext.json")],
                   check=True)
    print("OM_SENSITIVITY_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
