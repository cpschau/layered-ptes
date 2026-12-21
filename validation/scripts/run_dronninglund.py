"""Optimise Dronninglund and produce Table 1 and Figures 3 and D.2."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import _system_validation as system  # noqa: E402
from layered_ptes.config import load_config  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results" / "dronninglund"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--highs", action="store_true", help="Use the open-source HiGHS solver")
    args = parser.parse_args()
    cfg = load_config(system.CONFIG)
    if args.highs:
        cfg["solver"] = {"name": "highs", "options": {}}
    result = system.run_system(cfg)
    metrics = system.metrics(result)
    metrics["solver"] = cfg["solver"]["name"]
    metrics["R_h"] = cfg["ptes"]["energy_to_power_ratio_h"]
    metrics["end"] = str(result.network.snapshots[-1])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    system.plot_thermocline_split(result).savefig(
        OUT / "thermocline.png", dpi=300, bbox_inches="tight")
    system.plot_monthly_profiles(result).savefig(
        OUT / "monthly_profiles.png", dpi=300, bbox_inches="tight")


if __name__ == "__main__":
    main()
