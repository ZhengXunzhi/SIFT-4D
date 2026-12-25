"""Compare two local Stereo4D evaluations in the same clip order."""

import argparse
import json
import math
from pathlib import Path


def read(folder, name):
    return json.loads((folder / name).read_text(encoding="utf-8"))


def compare(reference, current):
    expected = read(reference, "per_scene.json")
    actual = read(current, "per_scene.json")
    if not expected or len(actual) != len(expected):
        raise ValueError("Expected two non-empty runs with the same number of clips.")
    failures = []
    worst = {}

    def check(key, old, new, clip):
        if isinstance(old, dict):
            for name, value in old.items():
                check(f"{key}.{name}", value, new[name], clip)
        elif isinstance(old, float):
            error = abs(new - old)
            worst[key] = max(error, worst.get(key, 0.0))
            if not math.isclose(old, new, rel_tol=1e-5, abs_tol=1e-6):
                failures.append((clip, key, old, new))
        elif old != new:
            failures.append((clip, key, old, new))

    for ref, test in zip(expected, actual):
        check("clip", ref, test, ref["clip_id"])
    check(
        "summary",
        read(reference, "summary.json"),
        read(current, "summary.json"),
        "summary",
    )
    report = {"max_abs_differences": worst, "mismatches": failures}
    (current / "comparison.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    if failures:
        raise ValueError(
            f"{len(failures)} differences exceed tolerance. Inspect {current / 'comparison.json'}"
        )
    print(
        f"All {len(expected)} clips and aggregate metrics agree within rtol=1e-5 and atol=1e-6."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("current", type=Path)
    args = p.parse_args()
    compare(args.reference, args.current)
