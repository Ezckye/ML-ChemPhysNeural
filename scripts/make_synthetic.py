"""Generate SYNTHETIC fixtures so the pipeline can run before real data exists.

Every target value here comes from a made-up formula plus noise. The molecules are
real structures, but the numbers attached to them are not measurements and must not
be used for anything except testing the code.
"""
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "data" / "synthetic"
rng = np.random.default_rng(0)

# family -> SMILES builder from chain length n
FAMILIES = {
    "alkane": lambda n: "C" * n,
    "alcohol": lambda n: "C" * n + "O",
    "ether": lambda n: "C" * (n // 2) + "O" + "C" * (n - n // 2),
    "ketone": lambda n: "CC(=O)" + "C" * (n - 2),
    "ester": lambda n: "CC(=O)O" + "C" * (n - 2),
    "perfluoroalkane": lambda n: "FC(F)(F)" + "C(F)(F)" * (n - 2) + "C(F)(F)F",
    "hydrofluoroether": lambda n: "CO" + "C(F)(F)" * (n - 2) + "C(F)(F)F",
    "siloxane": lambda n: "C[Si](C)(C)O" + "[Si](C)(C)O" * (n - 3) + "[Si](C)(C)C",
}
POLARITY = dict(alkane=0, alcohol=3, ether=1, ketone=1.5, ester=1.5,
                perfluoroalkane=-1, hydrofluoroether=-0.5, siloxane=-0.5)


def molecule() -> pd.DataFrame:
    rows = []
    for fam, build in FAMILIES.items():
        for n in range(3, 11):
            bp = 250 + 22 * n + 25 * POLARITY[fam] + rng.normal(0, 4)
            for T in (283.15, 298.15, 323.15):
                visc = np.exp(-1.5 + 0.25 * n + 0.4 * POLARITY[fam] - 0.02 * (T - 298.15) + rng.normal(0, 0.08))
                rows.append(dict(smiles=build(n), family=fam, temperature_K=T,
                                 boiling_point_K=round(bp, 2), viscosity_mPa_s=round(visc, 4)))
    df = pd.DataFrame(rows)
    df.loc[rng.random(len(df)) < 0.2, "viscosity_mPa_s"] = np.nan  # missing labels, as in archives
    return df


def formulation() -> pd.DataFrame:
    rows = []
    for base in ("ethylene_glycol", "propylene_glycol"):
        for pkg in ("A", "B", "C"):
            pkg_effect = {"A": 1.0, "B": 0.7, "C": 0.5}[pkg]
            for _ in range(50):
                g = rng.uniform(0.2, 0.6)
                pH = rng.uniform(7.0, 10.5)
                inh = rng.uniform(0.5, 5.0)
                cond = rng.uniform(1, 500)
                T = rng.uniform(283.15, 353.15)
                k = 0.60 - 0.40 * g + 0.001 * (T - 298.15) - (0.02 if base == "propylene_glycol" else 0)
                visc = np.exp(-0.1 + 3.2 * g + (0.4 if base == "propylene_glycol" else 0) - 0.025 * (T - 298.15))
                corr = 30 * pkg_effect * np.exp(-0.5 * inh) * (1 + cond / 250) * (1 + 0.3 * (pH - 8.5) ** 2)
                rows.append(dict(
                    family=f"{base}-pkg{pkg}", base_fluid=base, glycol_fraction=round(g, 4), pH=round(pH, 2),
                    inhibitor_wt_pct=round(inh, 3), water_conductivity_uS_cm=round(cond, 1),
                    temperature_K=round(T, 2),
                    thermal_conductivity_W_mK=round(k + rng.normal(0, 0.005), 4),
                    viscosity_mPa_s=round(visc * np.exp(rng.normal(0, 0.05)), 4),
                    corrosion_rate_um_yr=round(corr * np.exp(rng.normal(0, 0.1)), 4),
                ))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name, df in (("molecule", molecule()), ("formulation", formulation())):
        path = OUT / f"{name}_SYNTHETIC.csv"
        df.to_csv(path, index=False)
        print(f"wrote {path} ({len(df)} rows)")
