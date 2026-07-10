"""
Cohen's kappa between the LLM judge and human labels.

Why kappa and not raw agreement %: raw agreement is inflated by chance
agreement when most labels fall in one bucket (e.g. if 80% of outputs are
genuinely "good," two random labelers already agree 64%+ of the time by
chance alone). Kappa subtracts out that chance-agreement rate, so a kappa
near 0 means "no better than chance" even if raw agreement looks high.

Standard interpretation bands (Landis & Koch 1977): <0 poor, 0-0.2 slight,
0.2-0.4 fair, 0.4-0.6 moderate, 0.6-0.8 substantial, 0.8-1.0 almost perfect.
This harness's bar: don't trust the judge below "moderate" (kappa >= 0.4).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass


def bucketize(score: float) -> str:
    """0-10 judge/human score -> 3-way category, used for kappa (not raw score diff)."""
    if score <= 3:
        return "low"
    if score <= 7:
        return "mid"
    return "high"


@dataclass
class KappaResult:
    kappa: float
    n: int
    observed_agreement: float
    expected_agreement: float
    confusion: dict[tuple[str, str], int]

    @property
    def band(self) -> str:
        if self.kappa < 0:
            return "poor (worse than chance)"
        if self.kappa < 0.2:
            return "slight"
        if self.kappa < 0.4:
            return "fair"
        if self.kappa < 0.6:
            return "moderate"
        if self.kappa < 0.8:
            return "substantial"
        return "almost perfect"


def cohen_kappa(labels_a: list[str], labels_b: list[str]) -> KappaResult:
    """Generic categorical Cohen's kappa. labels_a/b must be equal length and paired by index."""
    if len(labels_a) != len(labels_b):
        raise ValueError("labels_a and labels_b must be the same length (paired)")
    n = len(labels_a)
    if n == 0:
        return KappaResult(kappa=0.0, n=0, observed_agreement=0.0, expected_agreement=0.0, confusion={})

    confusion: Counter[tuple[str, str]] = Counter(zip(labels_a, labels_b))
    observed = sum(v for (a, b), v in confusion.items() if a == b) / n

    count_a = Counter(labels_a)
    count_b = Counter(labels_b)
    categories = set(count_a) | set(count_b)
    expected = sum((count_a.get(c, 0) / n) * (count_b.get(c, 0) / n) for c in categories)

    kappa = 0.0 if expected == 1.0 else (observed - expected) / (1 - expected)

    return KappaResult(
        kappa=kappa, n=n, observed_agreement=observed, expected_agreement=expected,
        confusion=dict(confusion),
    )
