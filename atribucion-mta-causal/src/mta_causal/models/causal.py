"""M3 de referencia: atribución contrafactual con modelo de resultado y ajuste por propensión.

Es la versión no secuencial del componente causal. Resume cada recorrido en
exposiciones por canal con decaimiento temporal (vidas medias de 3, 7 y 14 días),
ajusta un modelo de resultado que incluye las variables del cliente y, opcionalmente
(``ipw=True``), repondera los recorridos por el inverso de la propensión de exposición. La atribución de un canal es
la caída de la probabilidad de conversión al anular sus exposiciones.

Sirve para dos fines: comprobar que la verdad del simulador es recuperable cuando se
ajusta la confusión observada, y ofrecer una línea base causal frente a la versión
secuencial (``sequence.py``).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import poisson
from sklearn.linear_model import LogisticRegression, PoissonRegressor

HALF_LIVES = (3.0, 7.0, 14.0)


def exposure_features(journeys: pd.DataFrame, users: pd.DataFrame, channels: list[str],
                      horizon: float | None = None) -> np.ndarray:
    """Matriz usuarios × (canales × vidas medias) de exposiciones con decaimiento."""
    end = journeys["ts"].max() if horizon is None else horizon
    ids = users["user_id"].to_numpy()
    pos = pd.Series(np.arange(ids.size), index=ids)
    j = journeys[journeys["user_id"].isin(pos.index)]
    rows = pos.loc[j["user_id"]].to_numpy()
    ch = pd.Categorical(j["channel"], categories=channels).codes
    F = np.zeros((ids.size, len(channels) * len(HALF_LIVES)))
    for h, hl in enumerate(HALF_LIVES):
        np.add.at(F, (rows, ch * len(HALF_LIVES) + h), np.power(0.5, (end - j["ts"].to_numpy()) / hl))
    return F


class CausalOutcomeModel:
    def __init__(self, channels: list[str], feature_cols=("x1", "x2", "x3"), C: float = 1.0, ipw: bool = False):
        self.channels, self.feature_cols, self.C, self.ipw = channels, list(feature_cols), C, ipw

    def _ipw(self, counts: np.ndarray, X: np.ndarray) -> np.ndarray:
        logw = np.zeros(len(X))
        for k in range(counts.shape[1]):
            n_k = counts[:, k]
            if n_k.max() == 0:
                continue
            mu = PoissonRegressor(alpha=1e-4, max_iter=300).fit(X, n_k).predict(X)
            logw += poisson.logpmf(n_k, n_k.mean()) - poisson.logpmf(n_k, mu)
        w = np.exp(np.clip(logw, *np.percentile(logw, [1, 99])))
        return w / w.mean()

    def _design(self, F, X):
        return np.hstack([F, X])

    def fit(self, journeys: pd.DataFrame, users: pd.DataFrame):
        self.horizon = journeys["ts"].max()
        F = exposure_features(journeys, users, self.channels, self.horizon)
        X = users[self.feature_cols].to_numpy()
        counts = (journeys[journeys["user_id"].isin(users["user_id"])]
                  .groupby(["user_id", "channel"]).size().unstack(fill_value=0)
                  .reindex(index=users["user_id"], columns=self.channels, fill_value=0).to_numpy())
        w = self._ipw(counts, X) if self.ipw else np.ones(len(X))
        self.model = LogisticRegression(C=self.C, max_iter=1000).fit(self._design(F, X), users["converted"], sample_weight=w)
        return self

    def predict(self, journeys, users) -> np.ndarray:
        F = exposure_features(journeys, users, self.channels, self.horizon)
        X = users[self.feature_cols].to_numpy()
        return self.model.predict_proba(self._design(F, X))[:, 1]

    def attribution(self, journeys, users) -> pd.Series:
        conv = users[users["converted"] == 1]
        F = exposure_features(journeys, conv, self.channels, self.horizon)
        X = conv[self.feature_cols].to_numpy()
        p_full = self.model.predict_proba(self._design(F, X))[:, 1]
        credit = []
        L = len(HALF_LIVES)
        for k in range(len(self.channels)):
            F2 = F.copy(); F2[:, k * L:(k + 1) * L] = 0
            credit.append(np.clip(p_full - self.model.predict_proba(self._design(F2, X))[:, 1], 0, None).sum())
        s = pd.Series(credit, index=self.channels)
        return s / s.sum()
