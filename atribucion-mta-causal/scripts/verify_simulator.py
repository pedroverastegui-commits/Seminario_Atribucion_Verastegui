"""Verificación del simulador (criterio CE1, episodio FEDS E1).

Para cada nivel de confusión y semilla calcula las estadísticas del simulador que se
comparan con las de referencia y comprueba que dos ejecuciones con la misma semilla
produzcan datos idénticos (misma huella SHA-256).

Uso:
    python scripts/verify_simulator.py --n-users 100000 --seeds 1 2 3 4 5
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mta_causal.simulator import CONFOUNDING, SimConfig, simulate  # noqa: E402

UCI_CONVERSION_RATE = 0.117  # Moro et al. (2014): 5 289 / 45 211


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-users", type=int, default=100_000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--out", default=str(ROOT / "results" / "ce1_verificacion.csv"))
    a = ap.parse_args()
    rows = []
    for level in CONFOUNDING:
        for seed in a.seeds:
            cfg = SimConfig(n_users=a.n_users, confounding=level, seed=seed)
            s1, s2 = simulate(cfg), simulate(cfg)
            per_user = s1.contacts.groupby("user_id").size().reindex(s1.users["user_id"], fill_value=0)
            rate = s1.users["converted"].mean()
            rows.append({
                "nivel_confusion": level, "semilla": seed, "usuarios": a.n_users,
                "tasa_conversion": round(rate, 4),
                "dif_rel_uci": round(abs(rate - UCI_CONVERSION_RATE) / UCI_CONVERSION_RATE, 4),
                "contactos_por_usuario": round(per_user.mean(), 3),
                "usuarios_sin_contacto": round((per_user == 0).mean(), 4),
                "contactos_p95": int(per_user.quantile(0.95)),
                "huella": s1.fingerprint()[:16],
                "reproducible": s1.fingerprint() == s2.fingerprint(),
                **{f"a_true_{k}": round(v, 4) for k, v in s1.true_attribution.items()},
            })
            print(rows[-1]["nivel_confusion"], seed, rows[-1]["tasa_conversion"], rows[-1]["reproducible"])
    out = pathlib.Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows); df.to_csv(out, index=False)
    print(df.groupby("nivel_confusion")[["tasa_conversion", "dif_rel_uci", "contactos_por_usuario"]].mean())
    print("guardado en", out)


if __name__ == "__main__":
    main()
