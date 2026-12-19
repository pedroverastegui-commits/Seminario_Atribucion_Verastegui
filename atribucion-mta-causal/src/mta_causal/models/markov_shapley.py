"""M1: cadena de Markov con efecto de remoción y valores de Shapley."""
from __future__ import annotations

from itertools import combinations
from math import factorial

import numpy as np
import pandas as pd

START, CONV, NULL = "_start", "_conv", "_null"


def _paths(journeys: pd.DataFrame, users: pd.DataFrame) -> list[tuple[list[str], int]]:
    conv = users.set_index("user_id")["converted"]
    out = []
    for uid, g in journeys.groupby("user_id", sort=False):
        out.append((g["channel"].tolist(), int(conv.get(uid, 0))))
    return out


def _conversion_prob(paths, channels, removed: str | None = None) -> float:
    states = [START] + channels + [CONV, NULL]
    idx = {s: i for i, s in enumerate(states)}
    T = np.zeros((len(states), len(states)))
    for seq, y in paths:
        seq = [START] + seq + [CONV if y else NULL]
        for a, b in zip(seq[:-1], seq[1:]):
            T[idx[a], idx[b]] += 1
    if removed is not None:  # quitar un canal: sus transiciones van a NULL
        r = idx[removed]
        col = T[:, r].copy(); T[:, r] = 0; T[:, idx[NULL]] += col
        T[r, :] = 0
    rs = T.sum(axis=1, keepdims=True)
    P = np.divide(T, rs, out=np.zeros_like(T), where=rs > 0)
    trans = [idx[START]] + [idx[c] for c in channels]
    Q = P[np.ix_(trans, trans)]
    R = P[np.ix_(trans, [idx[CONV]])]
    absorb = np.linalg.solve(np.eye(len(trans)) - Q + 1e-12 * np.eye(len(trans)), R)
    return float(absorb[0, 0])


def markov_attribution(journeys, users, channels) -> pd.Series:
    paths = _paths(journeys, users)
    p = _conversion_prob(paths, channels)
    eff = pd.Series({c: 1 - _conversion_prob(paths, channels, c) / p for c in channels})
    eff = eff.clip(lower=0)
    return eff / eff.sum()


def shapley_attribution(journeys, users, channels) -> pd.Series:
    """Shapley exacto con v(S) = conversiones de usuarios cuyo conjunto de canales ⊆ S."""
    conv = users.set_index("user_id")["converted"]
    sets = journeys.groupby("user_id")["channel"].agg(frozenset)
    counts = pd.DataFrame({"set": sets, "y": conv.reindex(sets.index).fillna(0)}).groupby("set")["y"].sum()
    def v(S):
        S = frozenset(S)
        return sum(y for s, y in counts.items() if s <= S)
    n = len(channels)
    phi = {}
    for c in channels:
        others = [x for x in channels if x != c]
        tot = 0.0
        for r in range(n):
            for S in combinations(others, r):
                w = factorial(r) * factorial(n - r - 1) / factorial(n)
                tot += w * (v(set(S) | {c}) - v(S))
        phi[c] = tot
    s = pd.Series(phi).clip(lower=0)
    return s / s.sum()
