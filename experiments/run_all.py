"""Run the manuscript experiments and literature comparisons."""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.synthetic import (  # noqa: E402
    oracle_allocation_report,
    run_pilot,
    run_table1,
    run_table2,
    save_json,
)
from robust_audit.diabetes import run_table5  # noqa: E402
from robust_audit.laws import signed_gaps  # noqa: E402
from robust_audit.motionsense import run_stairs_sensitivity, run_stairs_table3  # noqa: E402
from robust_audit.ravdess import speech_counts  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="small Monte Carlo sizes")
    parser.add_argument("--skip-table1", action="store_true")
    parser.add_argument("--skip-pilot", action="store_true")
    parser.add_argument("--skip-table2", action="store_true")
    parser.add_argument("--skip-motionsense", action="store_true")
    args = parser.parse_args()

    n_table1 = 200 if args.quick else 5000
    n_pilot = 200 if args.quick else 5000
    n_table2 = 50 if args.quick else 1000
    seeds = range(1000, 1005) if args.quick else range(1000, 1050)

    results = {
        "gaps": {
            "additive": signed_gaps("main", "additive"),
            "or": signed_gaps("main", "or"),
            "xor": signed_gaps("xor", "xor"),
        },
        "ravdess_counts": speech_counts(),
    }
    print("oracle allocation...", flush=True)
    results["oracle_allocation"] = oracle_allocation_report()
    save_json("oracle_allocation.json", results["oracle_allocation"])

    if not args.skip_table1:
        print(f"table 1 Monte Carlo n={n_table1}...", flush=True)
        results["table1"] = run_table1(nrep=n_table1)
        save_json("table1.json", results["table1"])

    if not args.skip_pilot:
        print(f"pilot study n={n_pilot}...", flush=True)
        results["pilot"] = run_pilot(nrep=n_pilot)
        save_json("pilot.json", results["pilot"])

    if not args.skip_table2:
        print(f"table 2 n={n_table2}...", flush=True)
        results["table2"] = run_table2(nrep=n_table2)
        save_json("table2.json", results["table2"])

    print("diabetes table 5...", flush=True)
    results["diabetes_random"] = run_table5("random")
    results["diabetes_bmi"] = run_table5("bmi")
    save_json("diabetes_random.json", results["diabetes_random"])
    save_json("diabetes_bmi.json", results["diabetes_bmi"])

    if not args.skip_motionsense:
        print("MotionSense stairs table 3...", flush=True)
        results["stairs_table3"] = run_stairs_table3(seeds=seeds)
        save_json("stairs_table3.json", results["stairs_table3"])
        print("MotionSense sensitivity...", flush=True)
        results["stairs_sensitivity"] = run_stairs_sensitivity(seeds=seeds)
        save_json("stairs_sensitivity.json", results["stairs_sensitivity"])

    save_json("summary.json", results)
    print(json.dumps({k: "saved" for k in results}, indent=2))


if __name__ == "__main__":
    main()
