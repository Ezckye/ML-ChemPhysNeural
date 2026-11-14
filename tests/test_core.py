from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from coolml.featurize import load_dataset
from coolml.metrics import coverage90, mae_per_target
from coolml.models import masked_gaussian_nll
from coolml.scaling import Scaler
from coolml.split import group_split
from coolml.train import run

ROOT = Path(__file__).resolve().parents[1]


def cfg(mode: str) -> dict:
    c = yaml.safe_load((ROOT / "configs" / f"{mode}.yaml").read_text())
    c["data"] = str(ROOT / c["data"])
    return c


@pytest.mark.parametrize("seed", range(5))
def test_no_family_on_both_sides(seed):
    groups = np.repeat([f"fam{i}" for i in range(8)], [5, 30, 12, 7, 20, 3, 15, 9])
    tr, va, te = group_split(groups, seed=seed)
    sets = [set(groups[i]) for i in (tr, va, te)]
    assert all(sets), "every split needs at least one family"
    assert not (sets[0] & sets[1]) and not (sets[0] & sets[2]) and not (sets[1] & sets[2])
    assert len(tr) + len(va) + len(te) == len(groups)


def test_split_with_one_dominant_family():
    groups = np.repeat(["big", "b", "c"], [90, 5, 5])
    for seed in range(10):
        assert all(len(part) for part in group_split(groups, seed=seed))


def test_split_needs_three_families():
    with pytest.raises(ValueError):
        group_split(np.array(["a", "a", "b"]))


def test_scaler_round_trip_with_missing_and_log():
    y = np.array([[300.0, 1.0], [350.0, np.nan], [400.0, 100.0]])
    s = Scaler(log_cols=[1]).fit(y)
    z = s.transform(y)
    assert np.isnan(z[1, 1]) and abs(np.nanmean(z[:, 1])) < 1e-9
    np.testing.assert_allclose(s.inverse(z), y, equal_nan=True)


def test_masked_nll_ignores_missing_labels():
    mean, logvar = torch.zeros(2, 2), torch.zeros(2, 2)
    a = masked_gaussian_nll(mean, logvar, torch.tensor([[1.0, float("nan")], [1.0, float("nan")]]))
    b = masked_gaussian_nll(mean, logvar, torch.tensor([[1.0, 1.0], [1.0, 1.0]]))
    assert torch.isfinite(a) and torch.isclose(a, b)


def test_metrics():
    y = np.array([[1.0, np.nan], [3.0, 2.0]])
    np.testing.assert_allclose(mae_per_target(y, np.zeros((2, 2))), [2.0, 2.0])
    np.testing.assert_allclose(coverage90(y, np.zeros((2, 2)), np.ones((2, 2))), [0.5, 0.0])


@pytest.mark.parametrize("mode", ["molecule", "formulation"])
def test_featurizer_shapes(mode):
    ds = load_dataset(cfg(mode))
    assert ds.X.shape == (len(ds), len(ds.feature_names))
    assert ds.y.shape == (len(ds), len(ds.target_names))
    assert np.isfinite(ds.X).all()


@pytest.mark.parametrize("mode", ["molecule", "formulation"])
def test_pipeline_runs_and_keeps_test_closed(mode):
    c = cfg(mode)
    c["mlp"] = {"hidden": 16, "layers": 2, "max_epochs": 3, "patience": 3, "seeds": 2}
    res = run(c, ["mean", "trees", "mlp"])
    for m in res["models"].values():
        assert "val" in m and "test" not in m
        assert np.isfinite(m["val"]["mae"]).all()
    assert "test" in run(c, ["mean"], open_test=True)["models"]["mean"]
