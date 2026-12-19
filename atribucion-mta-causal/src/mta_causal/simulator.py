"""Simulador de recorridos multicanal con atribución verdadera conocida.

Escenario bancario con cinco canales. Cada usuario tiene una intención latente ``u``
que aumenta su exposición a los canales (con un peso que define el nivel de
confusión) y, a la vez, su probabilidad de convertir. El banco no observa ``u``,
pero sí tres variables del cliente correlacionadas con ella (``x1``-``x3``).

La atribución verdadera del canal k es la proporción de conversiones que no
habrían ocurrido sin los contactos de ese canal. Se obtiene simulando cada usuario
con y sin el canal con los mismos números aleatorios (números aleatorios comunes),
de modo que la diferencia se deba solo al canal.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

CHANNELS = ["email", "sms", "app_push", "display", "asesor"]

# Niveles de confusión: peso de la intención latente sobre la exposición.
CONFOUNDING = {"bajo": 0.3, "medio": 0.8, "alto": 1.5}


@dataclass
class SimConfig:
    n_users: int = 100_000
    confounding: str = "alto"
    seed: int = 1
    window_days: float = 30.0
    # Intensidad media de contactos por canal (contactos por usuario en la ventana)
    base_rate: dict = field(default_factory=lambda: {
        "email": 2.0, "sms": 1.2, "app_push": 1.5, "display": 2.5, "asesor": 0.3})
    # Efecto causal de cada contacto sobre el logit de conversión
    effect: dict = field(default_factory=lambda: {
        "email": 0.12, "sms": 0.10, "app_push": 0.08, "display": 0.04, "asesor": 0.45})
    # Sensibilidad de la exposición de cada canal a la intención (antes del peso de confusión)
    targeting: dict = field(default_factory=lambda: {
        "email": 0.6, "sms": 0.8, "app_push": 1.0, "display": 1.2, "asesor": 0.4})
    cost: dict = field(default_factory=lambda: {
        "email": 0.01, "sms": 0.05, "app_push": 0.005, "display": 0.02, "asesor": 2.5})
    click_prob: dict = field(default_factory=lambda: {
        "email": 0.08, "sms": 0.05, "app_push": 0.10, "display": 0.01, "asesor": 0.0})
    intent_on_conversion: float = 1.0
    proxy_noise: float = 0.5  # ruido de las variables observadas del cliente respecto de la intención
    decay_days: float = 7.0  # vida media del efecto de un contacto
    target_conversion_rate: float = 0.117  # UCI Bank Marketing


@dataclass
class Simulation:
    contacts: pd.DataFrame  # user_id, ts, channel, click, cost
    users: pd.DataFrame     # user_id, x1, x2, x3, converted
    true_attribution: pd.Series  # proporción por canal, suma 1
    config: SimConfig

    def fingerprint(self) -> str:
        """Huella SHA-256 de los datos generados (para verificar reproducibilidad)."""
        h = hashlib.sha256()
        h.update(pd.util.hash_pandas_object(self.contacts, index=False).values.tobytes())
        h.update(pd.util.hash_pandas_object(self.users, index=False).values.tobytes())
        return h.hexdigest()


def _logit_contrib(ts: np.ndarray, effect: float, end: float, decay: float) -> np.ndarray:
    return effect * np.power(0.5, (end - ts) / decay)


def simulate(cfg: SimConfig) -> Simulation:
    rng = np.random.default_rng(cfg.seed)
    n = cfg.n_users
    gamma = CONFOUNDING[cfg.confounding]
    u = rng.standard_normal(n)
    X = np.column_stack([u + cfg.proxy_noise * rng.standard_normal(n) for _ in range(3)])

    rows = []
    contrib = np.zeros((n, len(CHANNELS)))
    for k, ch in enumerate(CHANNELS):
        lam = cfg.base_rate[ch] * np.exp(gamma * cfg.targeting[ch] * u - 0.5 * (gamma * cfg.targeting[ch]) ** 2)
        cnt = rng.poisson(lam)
        uid = np.repeat(np.arange(n), cnt)
        ts = rng.uniform(0, cfg.window_days, size=uid.size)
        click = rng.random(uid.size) < cfg.click_prob[ch]
        np.add.at(contrib[:, k], uid, _logit_contrib(ts, cfg.effect[ch], cfg.window_days, cfg.decay_days))
        rows.append(pd.DataFrame({"user_id": uid, "ts": ts, "channel": ch, "click": click,
                                  "cost": cfg.cost[ch]}))
    contacts = pd.concat(rows, ignore_index=True).sort_values(["user_id", "ts"], ignore_index=True)

    base = cfg.intent_on_conversion * u
    total = contrib.sum(axis=1)
    b0 = _calibrate_intercept(base + total, cfg.target_conversion_rate)
    U = rng.random(n)  # números aleatorios comunes
    conv_full = U < _sigmoid(b0 + base + total)

    lost = np.zeros(len(CHANNELS))
    for k in range(len(CHANNELS)):
        conv_without = U < _sigmoid(b0 + base + total - contrib[:, k])
        lost[k] = np.sum(conv_full & ~conv_without)
    true_attr = pd.Series(lost / lost.sum(), index=CHANNELS, name="a_true")

    users = pd.DataFrame({"user_id": np.arange(n), "x1": X[:, 0], "x2": X[:, 1], "x3": X[:, 2],
                          "converted": conv_full.astype(int)})
    return Simulation(contacts, users, true_attr, cfg)


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def _calibrate_intercept(z: np.ndarray, rate: float) -> float:
    lo, hi = -15.0, 5.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if _sigmoid(mid + z).mean() > rate:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2
