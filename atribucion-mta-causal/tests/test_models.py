import numpy as np
import pandas as pd
from mta_causal.models import markov_attribution, rule_attribution, shapley_attribution
from mta_causal.models.causal import CausalOutcomeModel
from mta_causal.journeys import build_journeys
from mta_causal.simulator import CHANNELS, SimConfig, simulate

SIM = simulate(SimConfig(n_users=6000, seed=4))
J = build_journeys(SIM.contacts)


def _is_dist(s):
    return np.isclose(s.sum(), 1.0) and (s >= 0).all() and list(s.index) == CHANNELS


def test_rules_are_distributions():
    for r in ["last_click", "first_click", "linear", "time_decay"]:
        assert _is_dist(rule_attribution(J, SIM.users, CHANNELS, r))


def test_last_click_toy_example():
    j = pd.DataFrame({"user_id": [0, 0, 1], "ts": [1, 2, 1], "channel": ["email", "sms", "email"]})
    u = pd.DataFrame({"user_id": [0, 1], "converted": [1, 1]})
    s = rule_attribution(j, u, ["email", "sms"], "last_click")
    assert s["email"] == 0.5 and s["sms"] == 0.5


def test_markov_and_shapley_are_distributions():
    assert _is_dist(markov_attribution(J, SIM.users, CHANNELS).reindex(CHANNELS))
    assert _is_dist(shapley_attribution(J, SIM.users, CHANNELS).reindex(CHANNELS))


def test_causal_reference_runs():
    full = build_journeys(SIM.contacts, max_len=10_000)
    m = CausalOutcomeModel(CHANNELS).fit(full, SIM.users)
    assert _is_dist(m.attribution(full, SIM.users))
