"""Turn a CSV into a Dataset. One featurizer per input mode, same output type."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Dataset:
    X: np.ndarray            # (n, d) features
    y: np.ndarray            # (n, t) targets, NaN where a label is missing
    groups: np.ndarray       # (n,) family label used for splitting
    feature_names: list[str]
    target_names: list[str]

    def subset(self, idx: np.ndarray) -> "Dataset":
        return Dataset(self.X[idx], self.y[idx], self.groups[idx], self.feature_names, self.target_names)

    def __len__(self) -> int:
        return len(self.X)


def _molecule_descriptors(smiles: str) -> dict[str, float]:
    from rdkit import Chem
    from rdkit.Chem import Crippen, Descriptors, Lipinski, rdMolDescriptors

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit could not parse SMILES: {smiles!r}")
    return {
        "mol_wt": Descriptors.MolWt(mol),
        "logp": Crippen.MolLogP(mol),
        "tpsa": rdMolDescriptors.CalcTPSA(mol),
        "h_donors": Lipinski.NumHDonors(mol),
        "h_acceptors": Lipinski.NumHAcceptors(mol),
        "rot_bonds": Lipinski.NumRotatableBonds(mol),
        "heavy_atoms": mol.GetNumHeavyAtoms(),
        "rings": rdMolDescriptors.CalcNumRings(mol),
        "frac_csp3": rdMolDescriptors.CalcFractionCSP3(mol),
        "n_fluorine": sum(a.GetSymbol() == "F" for a in mol.GetAtoms()),
        "n_oxygen": sum(a.GetSymbol() == "O" for a in mol.GetAtoms()),
        "n_silicon": sum(a.GetSymbol() == "Si" for a in mol.GetAtoms()),
    }


def _features(df: pd.DataFrame, mode: str, fcfg: dict) -> pd.DataFrame:
    parts = []
    if mode == "molecule":
        cache = {s: _molecule_descriptors(s) for s in df[fcfg["smiles_column"]].unique()}
        parts.append(pd.DataFrame([cache[s] for s in df[fcfg["smiles_column"]]], index=df.index))
    elif mode != "formulation":
        raise ValueError(f"Unknown mode: {mode!r}")
    if fcfg.get("numeric"):
        parts.append(df[fcfg["numeric"]].astype(float))
    if fcfg.get("categorical"):
        parts.append(pd.get_dummies(df[fcfg["categorical"]], dtype=float))
    return pd.concat(parts, axis=1)


def load_dataset(cfg: dict) -> Dataset:
    df = pd.read_csv(cfg["data"])
    feats = _features(df, cfg["mode"], cfg["featurizer"])
    if feats.isna().any().any():
        raise ValueError("Features contain missing values; clean the data first.")
    return Dataset(
        X=feats.to_numpy(dtype=np.float64),
        y=df[cfg["targets"]].to_numpy(dtype=np.float64),
        groups=df[cfg["group_column"]].astype(str).to_numpy(),
        feature_names=list(feats.columns),
        target_names=list(cfg["targets"]),
    )
