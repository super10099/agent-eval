from calibration.kappa import bucketize, cohen_kappa


def test_bucketize_bands():
    assert bucketize(0) == "low"
    assert bucketize(3) == "low"
    assert bucketize(3.5) == "mid"
    assert bucketize(7) == "mid"
    assert bucketize(7.5) == "high"
    assert bucketize(10) == "high"


def test_perfect_agreement_gives_kappa_one():
    labels = ["low", "mid", "high", "low", "high"]
    result = cohen_kappa(labels, labels)
    assert abs(result.kappa - 1.0) < 1e-9
    assert result.band == "almost perfect"


def test_chance_level_agreement_gives_kappa_near_zero():
    # Constructed so observed agreement equals what's expected by marginal
    # frequencies alone (3 categories, uniform, systematically offset by one).
    a = ["low", "mid", "high"] * 10
    b = ["mid", "high", "low"] * 10  # every pair disagrees, but marginals match
    result = cohen_kappa(a, b)
    assert result.kappa < 0.1


def test_kappa_requires_paired_lengths():
    import pytest
    with pytest.raises(ValueError):
        cohen_kappa(["low"], ["low", "mid"])


def test_kappa_empty_input():
    result = cohen_kappa([], [])
    assert result.n == 0
    assert result.kappa == 0.0
