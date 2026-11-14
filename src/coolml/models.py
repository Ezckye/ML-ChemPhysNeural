"""Models. All work in scaled space: fit(X, y, Xval, yval), predict(X) -> (mean, std or None).

y may contain NaN where a label is missing; every model ignores those entries.
"""
from __future__ import annotations

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from torch import nn


class MeanBaseline:
    def fit(self, X, y, Xval=None, yval=None):
        self.mean = np.nanmean(y, axis=0)
        return self

    def predict(self, X):
        return np.tile(self.mean, (len(X), 1)), None


class Trees:
    """M0: one gradient-boosted model per property."""

    def __init__(self, seed: int = 0):
        self.seed = seed

    def fit(self, X, y, Xval=None, yval=None):
        self.models = []
        for j in range(y.shape[1]):
            have = ~np.isnan(y[:, j])
            m = HistGradientBoostingRegressor(min_samples_leaf=5, random_state=self.seed)
            self.models.append(m.fit(X[have], y[have, j]))
        return self

    def predict(self, X):
        return np.column_stack([m.predict(X) for m in self.models]), None


def masked_gaussian_nll(mean: torch.Tensor, logvar: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Gaussian negative log-likelihood averaged over the labels that exist."""
    mask = ~torch.isnan(y)
    y = torch.where(mask, y, torch.zeros_like(y))
    nll = 0.5 * (logvar + (y - mean) ** 2 / logvar.exp())
    return (nll * mask).sum() / mask.sum().clamp(min=1)


class _Net(nn.Module):
    def __init__(self, d_in: int, d_out: int, hidden: int, layers: int):
        super().__init__()
        blocks, d = [], d_in
        for _ in range(layers):
            blocks += [nn.Linear(d, hidden), nn.SiLU()]
            d = hidden
        self.body = nn.Sequential(*blocks)
        self.mean = nn.Linear(d, d_out)      # one output per property
        self.logvar = nn.Linear(d, d_out)

    def forward(self, x):
        h = self.body(x)
        return self.mean(h), self.logvar(h).clamp(-10, 5)


class MLPEnsemble:
    """Fully connected network with mean and variance outputs, trained with several seeds.

    Used as M1 for formulation mode, as a stand-in for the graph network in molecule
    mode, and later as M2.
    """

    def __init__(self, hidden=256, layers=4, lr=1e-3, batch_size=64, max_epochs=300, patience=30, seeds=5):
        self.hidden, self.layers, self.lr = hidden, layers, lr
        self.batch_size, self.max_epochs, self.patience, self.seeds = batch_size, max_epochs, patience, seeds

    def _fit_one(self, seed, X, y, Xv, yv):
        torch.manual_seed(seed)
        net = _Net(X.shape[1], y.shape[1], self.hidden, self.layers)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.max_epochs)
        gen = torch.Generator().manual_seed(seed)
        best, best_state, bad = float("inf"), None, 0
        for _ in range(self.max_epochs):
            net.train()
            for idx in torch.randperm(len(X), generator=gen).split(self.batch_size):
                opt.zero_grad()
                masked_gaussian_nll(*net(X[idx]), y[idx]).backward()
                opt.step()
            sched.step()
            net.eval()
            with torch.no_grad():
                v = masked_gaussian_nll(*net(Xv), yv).item()
            if v < best - 1e-5:
                best, bad = v, 0
                best_state = {k: t.clone() for k, t in net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        net.load_state_dict(best_state)
        return net

    def fit(self, X, y, Xval, yval):
        t = lambda a: torch.as_tensor(a, dtype=torch.float32)
        self.nets = [self._fit_one(s, t(X), t(y), t(Xval), t(yval)) for s in range(self.seeds)]
        return self

    def predict(self, X):
        X = torch.as_tensor(X, dtype=torch.float32)
        with torch.no_grad():
            outs = [net(X) for net in self.nets]
        means = np.stack([m.numpy() for m, _ in outs])
        variances = np.stack([lv.exp().numpy() for _, lv in outs])
        # predicted noise plus disagreement between seeds
        total_var = variances.mean(axis=0) + means.var(axis=0)
        return means.mean(axis=0), np.sqrt(total_var)


# M1 graph network (molecule mode): not written yet. See PLAN.md section 5, step 4.
# It should take a molecular graph plus simulation descriptors and temperature, and
# return the same (mean, std) pair so it drops into train.py unchanged.
