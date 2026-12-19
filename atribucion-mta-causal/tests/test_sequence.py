import numpy as np
import pytest

torch = pytest.importorskip("torch")
from mta_causal.journeys import build_journeys, split_users  # noqa: E402
from mta_causal.models.sequence import SequenceModel, TrainConfig, to_tensors  # noqa: E402
from mta_causal.simulator import CHANNELS, SimConfig, simulate  # noqa: E402


@pytest.mark.parametrize("causal", [False, True])
def test_sequence_models_train_and_attribute(causal):
    sim = simulate(SimConfig(n_users=2000, seed=1))
    jr = build_journeys(sim.contacts)
    sp = split_users(sim.users, sim.contacts, temporal=False)
    parts = {k: to_tensors(jr, sim.users[sim.users["user_id"].isin(v)], CHANNELS) for k, v in sp.items()}
    m = SequenceModel(CHANNELS, causal, TrainConfig(max_epochs=2)).fit(parts["train"], parts["val"])
    a = m.attribution(*parts["test"])
    assert np.isclose(a.sum(), 1.0) and (a >= 0).all()
