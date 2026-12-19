"""Ejecuta el experimento de H2 en el simulador: atribución estimada frente a la verdadera.

Uso:
    python scripts/run_h2.py --n-users 20000 --seeds 1 --levels alto          # prueba rápida
    python scripts/run_h2.py --config configs/h2_simulador.yaml               # diseño completo

Escribe un registro por modelo, nivel de confusión y semilla en ``results/h2.csv``
(ficha de registro, Anexo A de la tesis).
"""
from __future__ import annotations

import argparse
import datetime as dt
import pathlib
import subprocess
import sys
import time

import pandas as pd
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mta_causal.evaluation import attribution_mae, attribution_spearman, predictive  # noqa: E402
from mta_causal.journeys import build_journeys, split_users  # noqa: E402
from mta_causal.models import markov_attribution, rule_attribution, shapley_attribution  # noqa: E402
from mta_causal.models.causal import CausalOutcomeModel  # noqa: E402
from mta_causal.simulator import CHANNELS, SimConfig, simulate  # noqa: E402


def commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "sin-commit"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--n-users", type=int, default=20000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1])
    ap.add_argument("--levels", nargs="+", default=["bajo", "medio", "alto"])
    ap.add_argument("--neural", action="store_true", help="incluye M2 y M3 (requiere PyTorch)")
    ap.add_argument("--max-epochs", type=int, default=50)
    ap.add_argument("--out", default=str(ROOT / "results" / "h2.csv"))
    a = ap.parse_args()
    if a.config:
        cfg = yaml.safe_load(open(a.config))
        a.n_users, a.seeds, a.levels, a.neural = cfg["n_users"], cfg["semillas"], cfg["niveles_confusion"], True
        a.max_epochs = cfg["entrenamiento"]["max_epochs"]

    rows = []
    for level in a.levels:
        for seed in a.seeds:
            sim = simulate(SimConfig(n_users=a.n_users, confounding=level, seed=seed))
            jr = build_journeys(sim.contacts)
            split = split_users(sim.users, sim.contacts, temporal=False, seed=seed)
            test_users = sim.users[sim.users["user_id"].isin(split["test"])]
            jt = jr[jr["user_id"].isin(split["test"])]
            est = {r: rule_attribution(jt, test_users, CHANNELS, r)
                   for r in ["last_click", "first_click", "linear", "time_decay"]}
            est["markov"] = markov_attribution(jt, test_users, CHANNELS)
            est["shapley"] = shapley_attribution(jt, test_users, CHANNELS)
            full = build_journeys(sim.contacts, max_len=10_000)
            tr_users = sim.users[sim.users["user_id"].isin(split["train"])]
            m3 = CausalOutcomeModel(CHANNELS).fit(full[full["user_id"].isin(split["train"])], tr_users)
            est["M3_ref"] = m3.attribution(full[full["user_id"].isin(split["test"])], test_users)
            extra = {}
            if a.neural:
                from mta_causal.models.sequence import SequenceModel, TrainConfig, to_tensors
                parts = {k: to_tensors(jr, sim.users[sim.users["user_id"].isin(v)], CHANNELS) for k, v in split.items()}
                for name, causal in [("M2", False), ("M3_seq", True)]:
                    t0 = time.time()
                    m = SequenceModel(CHANNELS, causal, TrainConfig(seed=seed, max_epochs=a.max_epochs)).fit(parts["train"], parts["val"])
                    est[name] = m.attribution(*parts["test"])
                    p, _ = m.predict(*parts["test"][:3])
                    extra[name] = {**predictive(parts["test"][3], p), "duracion_s": round(time.time() - t0, 1)}
            for name, s in est.items():
                rows.append({"id_ejecucion": f"H2-{name}-{level}-s{seed}", "hipotesis": "H2", "fuente": "simulador",
                             "modelo": name, "condicion": level, "semilla": seed, "commit": commit(),
                             "hash_datos": sim.fingerprint()[:16], "mae": attribution_mae(s, sim.true_attribution),
                             "spearman": attribution_spearman(s, sim.true_attribution),
                             **extra.get(name, {}), "fecha": dt.datetime.now().isoformat(timespec="seconds")})
            print(level, seed, {k: round(attribution_mae(v, sim.true_attribution), 4) for k, v in est.items()})
    out = pathlib.Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print("guardado en", out)


if __name__ == "__main__":
    main()
