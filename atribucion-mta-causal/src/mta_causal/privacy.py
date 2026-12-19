"""Capa de privacidad: reportes agregados por ventana, con retraso y con ruido de Laplace.

Emula las APIs de medición con privacidad diferencial: en lugar de saber qué usuario
convirtió, el anunciante recibe conteos de conversiones por canal y ventana, con
retraso y con ruido de escala sensibilidad/ε.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

WINDOWS = {"diaria": 1.0, "semanal": 7.0}
DELAYS_H = (24, 72)
EPSILONS = (0.5, 1.0, 4.0)


def conditions():
    """Las 12 condiciones del factorial 2 × 2 × 3 de H5."""
    return [{"window": w, "delay_h": d, "epsilon": e} for w in WINDOWS for d in DELAYS_H for e in EPSILONS]


def aggregate_reports(conversions: pd.DataFrame, window: str, delay_h: float, epsilon: float,
                      horizon_days: float, sensitivity: float = 1.0, seed: int = 0) -> pd.DataFrame:
    """``conversions``: columnas ``ts`` (día de la conversión) y ``channel`` (canal atribuido
    por la regla del reporte). Devuelve conteos ruidosos por ventana y canal, solo de las
    ventanas cuyo reporte ya llegó antes de ``horizon_days``."""
    rng = np.random.default_rng(seed)
    width = WINDOWS[window]
    c = conversions.assign(win=np.floor(conversions["ts"] / width).astype(int))
    counts = c.groupby(["win", "channel"]).size().rename("count").reset_index()
    counts["available_at"] = (counts["win"] + 1) * width + delay_h / 24.0
    counts = counts[counts["available_at"] <= horizon_days].copy()
    counts["noisy_count"] = counts["count"] + rng.laplace(0.0, sensitivity / epsilon, len(counts))
    return counts
