"""
Computes Cohen's kappa between calibration/labeled_outputs.jsonl (human
labels) and the judge scores already recorded for those same runs.

No API calls — this only reads scores that were already collected by
`agent-eval score`. Run after adding more rows to labeled_outputs.jsonl.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from calibration.kappa import bucketize, cohen_kappa


def main() -> None:
    path = Path(__file__).parent / "labeled_outputs.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

    human_labels = [bucketize(r["human_score"]) for r in rows]
    judge_labels = [bucketize(r["judge_score"]) for r in rows]

    result = cohen_kappa(human_labels, judge_labels)

    print(f"n={result.n}")
    print(f"observed agreement={result.observed_agreement:.3f}  expected(chance)={result.expected_agreement:.3f}")
    print(f"kappa={result.kappa:.3f}  ({result.band})")
    print("confusion (human, judge) -> count:")
    for (h, j), count in sorted(result.confusion.items()):
        print(f"  ({h:>4}, {j:>4}) -> {count}")

    if result.n < 20:
        print(f"\nWARNING: n={result.n} is far below the ~30 labels this harness's own design "
              "doc calls for. Treat this kappa as directional only, not a trustworthy estimate "
              "-- do not gate CI on it. Add more rows to labeled_outputs.jsonl and re-run.")

    if result.kappa < 0.4:
        print(f"\nBELOW TRUST THRESHOLD (kappa={result.kappa:.3f} < 0.4, 'moderate'): "
              "do not treat this judge's scores as ground truth without a human in the loop.")


if __name__ == "__main__":
    main()
