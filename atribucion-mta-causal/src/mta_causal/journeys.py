"""Construcción de recorridos y partición sin fuga de información."""
from __future__ import annotations

import numpy as np
import pandas as pd


def build_journeys(contacts: pd.DataFrame, max_len: int = 20) -> pd.DataFrame:
    """Conserva los últimos ``max_len`` contactos de cada usuario, en orden temporal,
    y agrega el tiempo desde el contacto anterior (``dt``)."""
    c = contacts.sort_values(["user_id", "ts"])
    c = c.groupby("user_id", sort=False).tail(max_len).copy()
    c["dt"] = c.groupby("user_id")["ts"].diff().fillna(0.0)
    c["pos"] = c.groupby("user_id").cumcount()
    return c.reset_index(drop=True)


def split_users(users: pd.DataFrame, contacts: pd.DataFrame, fracs=(0.6, 0.2, 0.2),
                temporal: bool = True, seed: int = 0) -> dict[str, np.ndarray]:
    """Asigna cada usuario a un solo subconjunto.

    Con ``temporal=True`` el orden lo da la fecha del primer contacto, de modo que
    entrenamiento < validación < prueba en el tiempo. Los usuarios sin contactos se
    reparten al azar con la misma proporción.
    """
    first = contacts.groupby("user_id")["ts"].min()
    ids = users["user_id"].to_numpy()
    rng = np.random.default_rng(seed)
    key = pd.Series(rng.random(ids.size), index=ids)
    if temporal:
        key.loc[first.index] = first.values
        key = key.rank(method="first")
    order = key.sort_values(kind="stable").index.to_numpy()
    n = order.size
    a, b = int(fracs[0] * n), int((fracs[0] + fracs[1]) * n)
    return {"train": order[:a], "val": order[a:b], "test": order[b:]}


def subsample_negatives(users: pd.DataFrame, rate: float, seed: int = 0) -> pd.DataFrame:
    """Submuestrea los usuarios sin conversión (solo en entrenamiento)."""
    rng = np.random.default_rng(seed)
    keep = (users["converted"] == 1) | (rng.random(len(users)) < rate)
    return users[keep]


def correct_probability(p: np.ndarray, rate: float) -> np.ndarray:
    """Corrige probabilidades estimadas con submuestreo de negativos de tasa ``rate``."""
    return p / (p + (1 - p) / rate)
