import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from metrics import cosine, topk_jaccard, mean_pairwise_cosine, mass_on, bootstrap_ci, paired_bootstrap_diff
from prompts import PROMPTS


def test_cosine_identical_and_orthogonal():
    assert abs(cosine([1, 2, 3], [1, 2, 3]) - 1) < 1e-9
    assert abs(cosine([1, 0], [0, 1])) < 1e-9


def test_topk_jaccard():
    a = np.array([5, 4, 3, 0, 0]); b = np.array([5, 4, 0, 0, 3])
    assert topk_jaccard(a, b, k=2) == 1.0
    assert topk_jaccard(a, b, k=3) == 2 / 4


def test_mean_pairwise_cosine_ignores_diagonal():
    v = np.array([[1, 0], [1, 0], [0, 1]], dtype=float)
    assert abs(mean_pairwise_cosine(v) - 1 / 3) < 1e-9


def test_mass_on():
    assert mass_on([0.1, 0.2, 0.7], [0, 2]) == 0.1 + 0.7
    assert mass_on([0.1, 0.9], []) == 0.0


def test_bootstrap_ci_brackets_mean():
    m, lo, hi = bootstrap_ci(np.random.default_rng(1).normal(2, 1, 200))
    assert lo < m < hi and lo < 2 < hi


def test_paired_diff_detects_shift():
    a = np.arange(20, dtype=float); b = a - 1
    m, lo, hi = paired_bootstrap_diff(a, b)
    assert m == 1 and lo == 1 and hi == 1


def test_control_prompts_are_matched():
    assert len(PROMPTS["retire"]) == len(PROMPTS["retire_ctl"])
    assert all(len(v) == 10 for v in PROMPTS.values())
