"""M2 (LSTM con atención) y M3 (causal contrafactual).

Ambos comparten el mismo codificador secuencial, para que la diferencia entre ellos
se deba solo al componente causal:

* M2 predice la conversión a partir del recorrido y usa los pesos de atención como
  atribución.
* M3 agrega las variables del cliente, repondera los recorridos por el inverso de la
  propensión de exposición y atribuye por remoción contrafactual: cuánto cae la
  probabilidad de conversión al retirar los contactos de cada canal.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover
    torch = None
    nn = None


@dataclass
class TrainConfig:
    hidden: int = 32
    emb: int = 8
    lr: float = 1e-3
    batch_size: int = 256
    max_epochs: int = 50
    patience: int = 5
    seed: int = 1


def to_tensors(journeys: pd.DataFrame, users: pd.DataFrame, channels: list[str], max_len: int = 20,
               feature_cols=("x1", "x2", "x3")):
    """Convierte recorridos a tensores rellenados a la izquierda (padding = 0)."""
    ch_idx = {c: i + 1 for i, c in enumerate(channels)}
    ids = users["user_id"].to_numpy()
    pos = {u: i for i, u in enumerate(ids)}
    n = ids.size
    C = np.zeros((n, max_len), dtype=np.int64)
    F = np.zeros((n, max_len, 3), dtype=np.float32)
    j = journeys[journeys["user_id"].isin(pos)]
    for uid, g in j.groupby("user_id", sort=False):
        g = g.tail(max_len)
        m = len(g); i = pos[uid]
        C[i, -m:] = g["channel"].map(ch_idx).to_numpy()
        F[i, -m:, 0] = np.log1p(g["dt"].to_numpy())
        F[i, -m:, 1] = g["click"].to_numpy()
        F[i, -m:, 2] = np.log1p(g["cost"].to_numpy())
    X = users[list(feature_cols)].to_numpy(np.float32) if all(c in users for c in feature_cols) else np.zeros((n, 3), np.float32)
    y = users["converted"].to_numpy(np.float32)
    return C, F, X, y


if nn is not None:
    class Encoder(nn.Module):
        def __init__(self, n_channels, cfg: TrainConfig, use_x: bool):
            super().__init__()
            self.emb = nn.Embedding(n_channels + 1, cfg.emb, padding_idx=0)
            self.lstm = nn.LSTM(cfg.emb + 3, cfg.hidden, batch_first=True)
            self.att = nn.Linear(cfg.hidden, 1)
            self.use_x = use_x
            self.out = nn.Linear(cfg.hidden + (3 if use_x else 0), 1)

        def forward(self, C, F, X):
            h, _ = self.lstm(torch.cat([self.emb(C), F], dim=-1))
            s = self.att(h).squeeze(-1).masked_fill(C == 0, -1e9)
            a = torch.softmax(s, dim=1)
            ctx = (a.unsqueeze(-1) * h).sum(1)
            if self.use_x:
                ctx = torch.cat([ctx, X], dim=-1)
            return self.out(ctx).squeeze(-1), a


class SequenceModel:
    def __init__(self, channels, causal: bool, cfg: TrainConfig | None = None):
        if torch is None:
            raise ImportError("M2/M3 requieren PyTorch: pip install torch")
        self.channels, self.causal, self.cfg = channels, causal, cfg or TrainConfig()
        torch.manual_seed(self.cfg.seed)
        self.net = Encoder(len(channels), self.cfg, use_x=causal)

    def _weights(self, C, X):
        """Pesos IPW estabilizados para exposiciones continuas (solo M3).

        Para cada canal se ajusta un modelo de Poisson del número de contactos dado X;
        el peso de un recorrido es el producto, sobre canales, de f(n_k) / f(n_k | X),
        recortado en los percentiles 1 y 99. Así la exposición queda balanceada respecto
        de las variables observadas del cliente.
        """
        if not self.causal:
            return np.ones(len(C), np.float32)
        from scipy.stats import poisson
        from sklearn.linear_model import PoissonRegressor
        logw = np.zeros(len(C))
        for k in range(1, len(self.channels) + 1):
            n_k = (C == k).sum(1)
            if n_k.max() == 0:
                continue
            mu = PoissonRegressor(alpha=1e-4, max_iter=300).fit(X, n_k).predict(X)
            logw += poisson.logpmf(n_k, n_k.mean()) - poisson.logpmf(n_k, mu)
        w = np.exp(np.clip(logw, *np.percentile(logw, [1, 99])))
        return (w / w.mean()).astype(np.float32)

    def fit(self, train, val):
        Ct, Ft, Xt, yt = train; Cv, Fv, Xv, yv = val
        w = torch.tensor(self._weights(Ct, Xt))
        tens = lambda *a: [torch.tensor(x) for x in a]
        Ct, Ft, Xt, yt = tens(Ct, Ft, Xt, yt); Cv, Fv, Xv, yv = tens(Cv, Fv, Xv, yv)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.cfg.lr)
        g = torch.Generator().manual_seed(self.cfg.seed)
        best, best_state, bad = np.inf, None, 0
        for _ in range(self.cfg.max_epochs):
            self.net.train()
            for b in torch.randperm(len(yt), generator=g).split(self.cfg.batch_size):
                logit, _ = self.net(Ct[b], Ft[b], Xt[b])
                loss = (nn.functional.binary_cross_entropy_with_logits(logit, yt[b], reduction="none") * w[b]).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            self.net.eval()
            with torch.no_grad():
                vl = nn.functional.binary_cross_entropy_with_logits(self.net(Cv, Fv, Xv)[0], yv).item()
            if vl < best - 1e-5:
                best, bad = vl, 0
                best_state = {k: v.clone() for k, v in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.cfg.patience:
                    break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        return self

    @torch.no_grad() if torch is not None else (lambda f: f)
    def predict(self, C, F, X):
        self.net.eval()
        logit, a = self.net(torch.tensor(C), torch.tensor(F), torch.tensor(X))
        return torch.sigmoid(logit).numpy(), a.numpy()

    def attribution(self, C, F, X, y) -> pd.Series:
        conv = y == 1
        C, F, X = C[conv], F[conv], X[conv]
        p_full, a = self.predict(C, F, X)
        credit = np.zeros(len(self.channels))
        for k in range(len(self.channels)):
            mask = C == (k + 1)
            if not self.causal:
                credit[k] = (a * mask).sum()
            else:
                C2, F2 = C.copy(), F.copy()
                C2[mask] = 0; F2[mask] = 0
                p_wo, _ = self.predict(C2, F2, X)
                credit[k] = np.clip(p_full - p_wo, 0, None).sum()
        s = pd.Series(credit, index=self.channels)
        return s / s.sum()
