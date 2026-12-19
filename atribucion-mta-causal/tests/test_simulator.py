import numpy as np
from scipy.stats import spearmanr
from mta_causal.simulator import CHANNELS, SimConfig, simulate


def test_reproducible_with_same_seed():
    a = simulate(SimConfig(n_users=3000, seed=7))
    b = simulate(SimConfig(n_users=3000, seed=7))
    assert a.fingerprint() == b.fingerprint()


def test_different_seed_changes_data():
    assert simulate(SimConfig(n_users=3000, seed=1)).fingerprint() != simulate(SimConfig(n_users=3000, seed=2)).fingerprint()


def test_conversion_rate_calibrated():
    sim = simulate(SimConfig(n_users=40000, seed=3))
    assert abs(sim.users["converted"].mean() - 0.117) / 0.117 <= 0.10  # criterio CE1


def test_true_attribution_is_distribution():
    sim = simulate(SimConfig(n_users=5000, seed=1))
    assert list(sim.true_attribution.index) == CHANNELS
    assert np.isclose(sim.true_attribution.sum(), 1.0) and (sim.true_attribution >= 0).all()


def test_confounding_raises_exposure_intent_link():
    def corr(level):
        s = simulate(SimConfig(n_users=20000, confounding=level, seed=1))
        n = s.contacts.groupby("user_id").size().reindex(s.users["user_id"], fill_value=0)
        return spearmanr(n, s.users["x1"]).statistic
    assert corr("alto") > corr("bajo")
