"""Métricas, replay offline de presupuesto y pruebas estadísticas."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import log_loss, roc_auc_score


# ---------------------------------------------------------------- métricas
def attribution_mae(est: pd.Series, true: pd.Series) -> float:
    est = est.reindex(true.index).fillna(0)
    return float(np.mean(np.abs(est - true)))


def attribution_spearman(est: pd.Series, true: pd.Series) -> float:
    return float(stats.spearmanr(est.reindex(true.index).fillna(0), true).statistic)


def predictive(y, p) -> dict:
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return {"auc": float(roc_auc_score(y, p)), "log_loss": float(log_loss(y, p))}


# ---------------------------------------------------------------- replay offline
def replay(contacts: pd.DataFrame, users: pd.DataFrame, attribution: pd.Series,
           budget_fraction: float) -> dict:
    """Replay de presupuesto (Ren et al., 2018).

    El presupuesto total es ``budget_fraction`` del gasto original y se reparte entre
    canales en proporción a la atribución por unidad de costo. Se recorren los contactos
    en orden temporal y se acepta cada uno si su canal aún tiene presupuesto. Una
    conversión se recupera si todos los contactos de su recorrido fueron aceptados.
    """
    spend_by_ch = contacts.groupby("channel")["cost"].sum()
    conv_users = set(users.loc[users["converted"] == 1, "user_id"])
    roi = (attribution.reindex(spend_by_ch.index).fillna(0) / spend_by_ch).clip(lower=0)
    budget = budget_fraction * spend_by_ch.sum() * roi / roi.sum()
    c = contacts.sort_values("ts")
    remaining = budget.to_dict()
    accepted = np.zeros(len(c), dtype=bool)
    for i, (ch, cost) in enumerate(zip(c["channel"].to_numpy(), c["cost"].to_numpy())):
        if remaining.get(ch, 0) >= cost:
            remaining[ch] -= cost
            accepted[i] = True
    c = c.assign(accepted=accepted)
    ok = c.groupby("user_id")["accepted"].all()
    recovered = int(sum(1 for u in conv_users if ok.get(u, False)))
    spent = float(c.loc[c["accepted"], "cost"].sum())
    return {"spent": spent, "conversions": recovered, "cpa": spent / recovered if recovered else np.inf}


# ---------------------------------------------------------------- pruebas
def paired_bootstrap(stat_fn, n_units: int, B: int = 1000, seed: int = 0, alpha: float = 0.05):
    """IC percentil de ``stat_fn(idx)`` remuestreando unidades (usuarios) con reemplazo.
    ``stat_fn`` debe calcular la diferencia entre modelos sobre los mismos índices."""
    rng = np.random.default_rng(seed)
    reps = np.array([stat_fn(rng.integers(0, n_units, n_units)) for _ in range(B)])
    lo, hi = np.quantile(reps, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi), reps


def _midrank(x):
    order = np.argsort(x); xs = x[order]; n = len(x)
    t = np.zeros(n); i = 0
    while i < n:
        j = i
        while j < n and xs[j] == xs[i]:
            j += 1
        t[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n); out[order] = t
    return out


def delong_noninferiority(y, p_new, p_ref, margin: float = 0.01) -> dict:
    """Prueba de DeLong para dos AUC correlacionadas, unilateral de no inferioridad:
    H0: AUC_new − AUC_ref ≤ −margin (DeLong et al., 1988; algoritmo de Sun y Xu, 2014)."""
    y = np.asarray(y).astype(bool)
    preds = np.vstack([p_new, p_ref])
    pos, neg = preds[:, y], preds[:, ~y]
    m, n = pos.shape[1], neg.shape[1]
    tx = np.array([_midrank(r) for r in pos]); ty = np.array([_midrank(r) for r in neg])
    tz = np.array([_midrank(r) for r in np.hstack([pos, neg])])
    auc = tz[:, :m].sum(1) / (m * n) - (m + 1) / (2 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1 - (tz[:, m:] - ty) / m
    S = np.cov(v01) / m + np.cov(v10) / n
    diff = auc[0] - auc[1]
    se = np.sqrt(S[0, 0] + S[1, 1] - 2 * S[0, 1])
    z = (diff + margin) / se
    return {"auc_new": float(auc[0]), "auc_ref": float(auc[1]), "diff": float(diff),
            "se": float(se), "z": float(z), "p_value": float(1 - stats.norm.cdf(z))}


def holm(pvalues) -> np.ndarray:
    """Valores p ajustados por Holm (1979)."""
    p = np.asarray(pvalues, float); m = p.size
    order = np.argsort(p)
    adj = np.empty(m); running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj
