"""M0: reglas heurísticas de atribución."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _weights(group: pd.DataFrame, rule: str, half_life: float) -> np.ndarray:
    m = len(group)
    if rule == "last_click":
        w = np.zeros(m); w[-1] = 1.0
    elif rule == "first_click":
        w = np.zeros(m); w[0] = 1.0
    elif rule == "linear":
        w = np.full(m, 1.0 / m)
    elif rule == "time_decay":
        age = group["ts"].max() - group["ts"].to_numpy()
        w = np.power(0.5, age / half_life); w = w / w.sum()
    else:
        raise ValueError(rule)
    return w


def rule_attribution(journeys: pd.DataFrame, users: pd.DataFrame, channels: list[str],
                     rule: str = "last_click", half_life: float = 7.0) -> pd.Series:
    """Proporción del crédito por canal entre las conversiones."""
    conv_ids = users.loc[users["converted"] == 1, "user_id"]
    j = journeys[journeys["user_id"].isin(conv_ids)]
    credit = pd.Series(0.0, index=channels)
    for _, g in j.groupby("user_id", sort=False):
        w = _weights(g, rule, half_life)
        credit = credit.add(pd.Series(w, index=g["channel"].to_numpy()).groupby(level=0).sum(), fill_value=0)
    return (credit / credit.sum()).reindex(channels).fillna(0.0)
