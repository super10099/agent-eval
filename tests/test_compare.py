from agent_eval.storage.compare import bootstrap_ci, compare, pass_at_k


class _FixedScore:
    """Duck-typed stand-in exposing task_id/composite_score, used to isolate
    compare()'s statistics from schemas.ScoreResult's own composite formula."""
    def __init__(self, task_id: str, composite_score: float):
        self.task_id = task_id
        self.composite_score = composite_score


def test_bootstrap_ci_narrow_for_identical_values():
    result = bootstrap_ci([0.8, 0.8, 0.8, 0.8], n_boot=500)
    assert result.mean == 0.8
    assert result.ci_low == result.ci_high == 0.8


def test_bootstrap_ci_empty_input():
    result = bootstrap_ci([], n_boot=100)
    assert result.mean == 0.0


def test_pass_at_k_known_values():
    # All successes -> pass^k = 1 regardless of k.
    assert pass_at_k([True, True, True], k=2) == 1.0
    # No successes -> pass^k = 0.
    assert pass_at_k([False, False, False], k=1) == 0.0
    # n=4, c=2, k=1: 1 - C(2,1)/C(4,1) = 1 - 2/4 = 0.5
    assert abs(pass_at_k([True, True, False, False], k=1) - 0.5) < 1e-9


def test_compare_detects_significant_improvement():
    baseline = [_FixedScore("t1", 0.3), _FixedScore("t1", 0.32), _FixedScore("t1", 0.28),
                _FixedScore("t2", 0.35), _FixedScore("t2", 0.33), _FixedScore("t2", 0.31)]
    candidate = [_FixedScore("t1", 0.9), _FixedScore("t1", 0.88), _FixedScore("t1", 0.91),
                 _FixedScore("t2", 0.85), _FixedScore("t2", 0.87), _FixedScore("t2", 0.89)]
    report = compare(baseline, candidate, "base", "cand", k=1, n_boot=1000)
    assert report.overall.significant
    assert report.overall.direction == "candidate better"
    assert report.overall.mean_diff > 0.4


def test_compare_no_significant_difference_on_noise():
    baseline = [_FixedScore("t1", 0.50), _FixedScore("t1", 0.52), _FixedScore("t1", 0.49),
                _FixedScore("t2", 0.51), _FixedScore("t2", 0.50), _FixedScore("t2", 0.48)]
    candidate = [_FixedScore("t1", 0.51), _FixedScore("t1", 0.49), _FixedScore("t1", 0.50),
                 _FixedScore("t2", 0.52), _FixedScore("t2", 0.49), _FixedScore("t2", 0.50)]
    report = compare(baseline, candidate, "base", "cand", k=1, n_boot=1000)
    assert not report.overall.significant


def test_compare_requires_shared_tasks():
    baseline = [_FixedScore("only_in_base", 0.5)]
    candidate = [_FixedScore("only_in_cand", 0.5)]
    report = compare(baseline, candidate, "base", "cand", n_boot=100)
    assert report.overall.n_shared_tasks == 0
    assert not report.overall.significant
