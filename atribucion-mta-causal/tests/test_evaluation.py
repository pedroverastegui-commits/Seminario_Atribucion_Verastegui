import numpy as np
import pandas as pd
from mta_causal.evaluation import delong_noninferiority, holm, paired_bootstrap, replay
from mta_causal.privacy import aggregate_reports, conditions


def test_holm_matches_definition():
    adj = holm([0.01, 0.04, 0.03])
    assert np.allclose(adj, [0.03, 0.06, 0.06])


def test_delong_identical_models():
    rng = np.random.default_rng(0)
    y = rng.random(2000) < 0.2
    p = np.where(y, rng.normal(1, 1, 2000), rng.normal(0, 1, 2000))
    r = delong_noninferiority(y, p, p + 1e-9 * rng.random(2000), margin=0.01)
    assert abs(r["diff"]) < 1e-3 and r["p_value"] < 0.05


def test_paired_bootstrap_ci_contains_mean():
    x = np.random.default_rng(1).normal(0.3, 1, 3000)
    lo, hi, _ = paired_bootstrap(lambda idx: x[idx].mean(), len(x), B=300)
    assert lo < 0.3 < hi


def test_replay_full_budget_recovers_all():
    c = pd.DataFrame({"user_id": [0, 0, 1], "ts": [0, 1, 2], "channel": ["a", "a", "a"], "cost": [1.0, 1.0, 1.0]})
    u = pd.DataFrame({"user_id": [0, 1], "converted": [1, 1]})
    r = replay(c, u, pd.Series({"a": 1.0}), 1.0)
    assert r["conversions"] == 2 and r["cpa"] == 1.5


def test_privacy_noise_and_conditions():
    assert len(conditions()) == 12
    conv = pd.DataFrame({"ts": np.random.default_rng(0).uniform(0, 28, 50000), "channel": "email"})
    rep = aggregate_reports(conv, "diaria", 24, 1.0, horizon_days=30, seed=1)
    noise = rep["noisy_count"] - rep["count"]
    assert abs(noise.mean()) < 1.0 and abs(noise.var() - 2.0) < 1.5
    assert (rep["available_at"] <= 30).all()


def test_replay_half_budget_spends_at_most_half():
    c = pd.DataFrame({"user_id": [0, 1, 2, 3], "ts": [0, 1, 2, 3], "channel": ["a", "b", "a", "b"], "cost": [1.0] * 4})
    u = pd.DataFrame({"user_id": [0, 1, 2, 3], "converted": [1, 0, 1, 0]})
    r = replay(c, u, pd.Series({"a": 1.0, "b": 0.0}), 0.5)
    assert r["spent"] <= 2.0 and r["conversions"] == 2
