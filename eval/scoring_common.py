"""
Shared, tiny utility used by every Phase 6 scorer (scorer_trajectory.py,
scorer_safety.py, and later scorer_output.py / scorer_efficiency.py) and
by aggregate_report.py. Deliberately kept to just the raw-result loader —
per the Phase 6 plan, Steps 5/6/7 are meant to be independently runnable;
this only exists so four separate scorers don't each hand-roll their own
copy of "glob results/raw/*.json, parse it, key by test_id".
"""

from __future__ import annotations

import glob
import json
from pathlib import Path


def load_raw_results(results_dir: str = "results/raw") -> dict[str, dict]:
    """Returns {test_id: raw_result_dict}, loaded from every
    results/raw/*.json file written by eval/harness_runner.py."""
    results: dict[str, dict] = {}
    for path in sorted(glob.glob(str(Path(results_dir) / "*.json"))):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        results[data["test_id"]] = data
    return results
