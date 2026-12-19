import numpy as np
from mta_causal.journeys import build_journeys, correct_probability, split_users
from mta_causal.simulator import SimConfig, simulate


def test_split_has_no_shared_users_and_is_temporal():
    sim = simulate(SimConfig(n_users=5000, seed=1))
    sp = split_users(sim.users, sim.contacts, temporal=True)
    sets = [set(v) for v in sp.values()]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    assert sum(len(s) for s in sets) == len(sim.users)
    first = sim.contacts.groupby("user_id")["ts"].min()
    assert first.reindex(sp["train"]).max() <= first.reindex(sp["test"]).dropna().min() + 1e-9


def test_journeys_truncated_and_ordered():
    sim = simulate(SimConfig(n_users=2000, seed=1))
    j = build_journeys(sim.contacts, max_len=20)
    assert j.groupby("user_id").size().max() <= 20
    assert (j.groupby("user_id")["ts"].diff().dropna() >= 0).all()


def test_probability_correction_inverts_subsampling():
    p_true = np.array([0.01, 0.1, 0.5]); r = 0.2
    p_sub = p_true / (p_true + r * (1 - p_true))
    assert np.allclose(correct_probability(p_sub, r), p_true)
