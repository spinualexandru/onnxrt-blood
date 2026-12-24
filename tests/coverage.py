"""Guard against lost coverage on the pinned backend suite."""
import collections
import csv
import json
from pathlib import Path
import sys


def main():
    directory = Path(sys.argv[1])
    expected = json.loads(Path(__file__).with_name("baseline.json").read_text())
    fixtures = json.loads((directory / "backend.json").read_text())
    direct = json.loads((directory / "ort.json").read_text())
    assert len(fixtures) == expected["total"] and fixtures.keys() == direct.keys()
    rejected = set(expected["rejected"])
    differences = set(expected["matches_ort_only"])
    fixture_only = set(expected["matches_fixture_only"])
    evaluator_only = set(expected["matches_evaluator_only"])
    seeded = set(expected["matches_seeded_evaluator"])
    regressions = []
    with (directory / "cases.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["case", "ONNX fixture run", "ONNX Runtime CPU run", "Blood rejection reason"])
        for case, (status, detail) in fixtures.items():
            writer.writerow([case, status, direct[case][0], detail if status == "rejected" else ""])
    for case, (status, detail) in fixtures.items():
        ref = direct[case][0]
        if status == "passed" and ref in ("passed", "ort_unavailable"):
            continue
        if status == "rejected" and case in rejected and ref == "rejected":
            continue
        if status == "matches_ort_only" and case in differences and ref == "passed":
            continue
        if status == "passed" and case in fixture_only and ref == "matches_fixture_only":
            continue
        if status == "matches_evaluator_only" and case in evaluator_only and ref == "ort_unavailable":
            continue
        if status == "matches_seeded_evaluator" and case in seeded and ref == "ort_unavailable":
            continue
        regressions.append((case, status, ref, detail))
    counts = collections.Counter(v[0] for v in direct.values())
    if regressions:
        raise SystemExit(f"Unexpected backend results: {regressions[:10]}")
    if counts["passed"] < expected["direct_matches"]:
        raise SystemExit(f'Only {counts["passed"]} direct comparisons completed')
    print("Backend coverage check passed")


if __name__ == "__main__":
    main()
