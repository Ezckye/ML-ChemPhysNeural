"""NIST ThermoML archive -> tidy table of pure-compound measurements.

Stage 1 (this file, top half): read the XML members straight from the .tgz and emit
one row per measured value. Stage 2 (bottom half): turn that table into the CSV that
molecule mode trains on.

Layout learned from the archive itself (ThermoML.v2020-09-30): each DataReport has
Compound entries keyed by nOrgNum, and PureOrMixtureData blocks holding Property
definitions, Constraints (fixed conditions), Variables, and NumValues rows.
"""
from __future__ import annotations

import tarfile
import xml.etree.ElementTree as ET
from collections import Counter
from typing import Iterator

WATER = "InChI=1S/H2O/h1H2"
GLYCOLS = {
    "InChI=1S/C2H6O2/c3-1-2-4/h3-4H,1-2H2": "ethylene glycol",
    "InChI=1S/C3H8O2/c1-3(5)2-4/h3-5H,2H2,1H3": "propylene glycol",
}

TIDY_COLUMNS = ["doi", "inchi", "name", "property", "prop_phase", "phases",
                "value", "temperature_K", "pressure_kPa", "uncertainty"]


def _text(el, path):
    found = el.find(path)
    return found.text.strip() if found is not None and found.text else None


def _float(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def parse_report(root: ET.Element, mixture_counts: Counter | None = None) -> Iterator[dict]:
    """Yield one dict per measured value for single-component datasets in one DataReport.

    If mixture_counts is given, binary water + glycol datasets are tallied into it as
    (glycol name, property) -> number of points. They are not yielded.
    """
    doi = _text(root, "{*}Citation/{*}sDOI")
    compounds = {}
    for c in root.findall("{*}Compound"):
        num = _text(c, "{*}RegNum/{*}nOrgNum")
        compounds[num] = (_text(c, "{*}sStandardInChI"), _text(c, "{*}sCommonName"))

    for block in root.findall("{*}PureOrMixtureData"):
        comps = [_text(c, "{*}RegNum/{*}nOrgNum") for c in block.findall("{*}Component")]
        props = {}
        for p in block.findall("{*}Property"):
            props[_text(p, "{*}nPropNumber")] = (
                _text(p, ".//{*}ePropName"),
                _text(p, "{*}PropPhaseID/{*}ePropPhase"),
            )
        points = block.findall("{*}NumValues")

        if len(comps) != 1:
            if mixture_counts is not None and len(comps) == 2:
                inchis = {compounds.get(c, (None, None))[0] for c in comps}
                glycol = inchis & GLYCOLS.keys()
                if WATER in inchis and glycol:
                    for name, _ in props.values():
                        mixture_counts[(GLYCOLS[glycol.pop()], name)] += len(points)
                        glycol = inchis & GLYCOLS.keys()
            continue

        inchi, name = compounds.get(comps[0], (None, None))
        phases = "|".join(sorted(_text(ph, "{*}ePhase") or "" for ph in block.findall("{*}PhaseID")))

        fixed = {}  # condition label -> value, e.g. "Pressure, kPa" -> 101.325
        for c in block.findall("{*}Constraint"):
            ctype = c.find("{*}ConstraintID/{*}ConstraintType")
            if ctype is not None and len(ctype):
                fixed[ctype[0].text.strip()] = _float(_text(c, "{*}nConstraintValue"))
        var_names = {}
        for v in block.findall("{*}Variable"):
            vtype = v.find("{*}VariableID/{*}VariableType")
            if vtype is not None and len(vtype):
                var_names[_text(v, "{*}nVarNumber")] = vtype[0].text.strip()

        for nv in points:
            cond = dict(fixed)
            for vv in nv.findall("{*}VariableValue"):
                label = var_names.get(_text(vv, "{*}nVarNumber"))
                if label:
                    cond[label] = _float(_text(vv, "{*}nVarValue"))
            for pv in nv.findall("{*}PropertyValue"):
                pname, pphase = props.get(_text(pv, "{*}nPropNumber"), (None, None))
                value = _float(_text(pv, "{*}nPropValue"))
                if pname is None or value is None:
                    continue
                yield {
                    "doi": doi, "inchi": inchi, "name": name,
                    "property": pname, "prop_phase": pphase, "phases": phases,
                    "value": value,
                    "temperature_K": cond.get("Temperature, K"),
                    "pressure_kPa": cond.get("Pressure, kPa"),
                    "uncertainty": _float(_text(pv, ".//{*}nCombExpandUncertValue")),
                }


def iter_archive(tgz_path: str, mixture_counts: Counter | None = None, skipped: list | None = None) -> Iterator[dict]:
    """Yield measurement rows from every .xml member, without extracting to disk."""
    with tarfile.open(tgz_path, "r:gz") as tf:
        for member in tf:
            if not (member.isfile() and member.name.endswith(".xml")):
                continue
            try:
                root = ET.parse(tf.extractfile(member)).getroot()
            except ET.ParseError:
                if skipped is not None:
                    skipped.append(member.name)
                continue
            yield from parse_report(root, mixture_counts)


# ---------------------------------------------------------------------------
# Stage 2: tidy table -> molecule-mode training CSV
# ---------------------------------------------------------------------------
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ATM_KPA = 101.325
T_BIN_K = 5.0          # repeated measurements are pooled into 5 K temperature bins
T_REFERENCE_K = 298.15  # row temperature for compounds that only have a boiling point

# archive property name -> (training column, factor to the column's unit)
LIQUID_TARGETS = {
    "Viscosity, Pa*s": ("viscosity_mPa_s", 1000.0),
    "Thermal conductivity, W/m/K": ("thermal_conductivity_W_mK", 1.0),
    "Relative permittivity at zero frequency": ("dielectric_constant", 1.0),
    "Mass density, kg/m3": ("density_kg_m3", 1.0),
}
TARGET_COLUMNS = ["boiling_point_K"] + [c for c, _ in LIQUID_TARGETS.values()]

# PROVISIONAL family rules: first match wins. The chemistry owner should review these
# and can override any compound through an (inchi, family) CSV.
_FAMILY_RULES = [
    ("siloxane", "[Si]O[Si]"),
    ("organosilicon", "[Si]"),
    ("fluorinated", "[F]"),
    ("halogenated", "[Cl,Br,I]"),
    ("other_heteroatom", "[!#1;!#6;!#7;!#8]"),
    ("carboxylic_acid", "C(=O)[OX2H1]"),
    ("amide", "C(=O)[NX3]"),
    ("ester", "[CX3](=O)[OX2][#6]"),
    ("nitrile", "C#N"),
    ("nitro", "[N+](=O)[O-]"),
    ("amine", "[NX3;!$(N-C=O)]"),
    ("polyol", "[OX2H1].[OX2H1]"),          # placeholder, handled by count below
    ("glycol_ether", "[OX2H1][#6]"),         # placeholder, needs an ether oxygen too
    ("alcohol", "[OX2H1][#6]"),
    ("carbonyl", "[CX3;!$(C[OX2,N])]=[OX1]"),
    ("ether", "[#6][OX2][#6]"),
    ("nitrogen_other", "[#7]"),
    ("oxygen_other", "[#8]"),
    ("aromatic_hydrocarbon", "c"),
    ("unsaturated_hydrocarbon", "[CX3]=[CX3]"),
    ("unsaturated_hydrocarbon", "C#C"),
]
_compiled = None


def classify_family(mol) -> str:
    """Provisional functional-group family for an RDKit molecule."""
    from rdkit import Chem

    global _compiled
    if _compiled is None:
        _compiled = [(name, Chem.MolFromSmarts(s)) for name, s in _FAMILY_RULES]
    n_oh = len(mol.GetSubstructMatches(Chem.MolFromSmarts("[OX2H1][#6;!$(C=O)]")))
    has_ether = mol.HasSubstructMatch(Chem.MolFromSmarts("[#6;!$(C=O)][OX2][#6;!$(C=O)]"))
    for name, patt in _compiled:
        if name == "polyol":
            if n_oh >= 2:
                return name
        elif name == "glycol_ether":
            if n_oh >= 1 and has_ether:
                return name
        elif name == "fluorinated":
            if mol.HasSubstructMatch(patt):
                has_ch = any(a.GetSymbol() == "C" and a.GetTotalNumHs() > 0 for a in mol.GetAtoms())
                return "hydrofluoro" if has_ch else "perfluoro"
        elif mol.HasSubstructMatch(patt):
            return name
    return "alkane"


def resolve_species(inchis) -> tuple[pd.DataFrame, dict]:
    """InChI -> SMILES and family. Drops unparseable, charged, multi-fragment and carbon-free species."""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    rows, dropped = [], {"unparseable": 0, "charged_or_multifragment": 0, "no_carbon": 0}
    for inchi in inchis:
        mol = Chem.MolFromInchi(inchi)
        if mol is None:
            dropped["unparseable"] += 1
        elif len(Chem.GetMolFrags(mol)) > 1 or any(a.GetFormalCharge() for a in mol.GetAtoms()
                                                   if not _is_nitro_atom(a)):
            dropped["charged_or_multifragment"] += 1
        elif not any(a.GetSymbol() == "C" for a in mol.GetAtoms()):
            dropped["no_carbon"] += 1
        else:
            rows.append({"inchi": inchi, "smiles": Chem.MolToSmiles(mol), "family": classify_family(mol)})
    return pd.DataFrame(rows, columns=["inchi", "smiles", "family"]), dropped


def _is_nitro_atom(atom) -> bool:
    """Nitro groups carry formal +/- charges on a neutral molecule; do not count them as ions."""
    if atom.GetSymbol() == "N" and atom.GetFormalCharge() == 1:
        return any(n.GetSymbol() == "O" and n.GetFormalCharge() == -1 for n in atom.GetNeighbors())
    if atom.GetSymbol() == "O" and atom.GetFormalCharge() == -1:
        return any(n.GetSymbol() == "N" and n.GetFormalCharge() == 1 for n in atom.GetNeighbors())
    return False


def interpolate_normal_bp(T: np.ndarray, P: np.ndarray, window=(50.0, 200.0)) -> float:
    """Normal boiling point from saturation points by interpolating ln P against 1/T.

    Only interpolates: needs a point on each side of 101.325 kPa, both inside `window`.
    Returns NaN otherwise.
    """
    T, P = np.asarray(T, float), np.asarray(P, float)
    ok = (P >= window[0]) & (P <= window[1]) & (T > 0)
    T, P = T[ok], P[ok]
    below, above = P <= ATM_KPA, P >= ATM_KPA
    if not below.any() or not above.any():
        return float("nan")
    i = np.flatnonzero(below)[np.argmax(P[below])]
    j = np.flatnonzero(above)[np.argmin(P[above])]
    if P[i] == P[j]:
        return float(np.mean([T[i], T[j]]))
    frac = (np.log(ATM_KPA) - np.log(P[i])) / (np.log(P[j]) - np.log(P[i]))
    return float(1.0 / (1.0 / T[i] + frac * (1.0 / T[j] - 1.0 / T[i])))


def boiling_points(tidy: pd.DataFrame) -> pd.DataFrame:
    """One normal boiling point per compound, with its source.

    Priority: (1) median of direct 'Normal boiling temperature' records;
    (2) interpolation of saturation data (boiling temperature at pressure P, and
    liquid vapour pressure) to 101.325 kPa.
    """
    direct = (tidy[tidy.property == "Normal boiling temperature, K"]
              .groupby("inchi").value.median().rename("boiling_point_K").to_frame())
    direct["bp_source"] = "direct"

    bt = tidy[tidy.property == "Boiling temperature at pressure P, K"]
    vp = tidy[(tidy.property == "Vapor or sublimation pressure, kPa") & (tidy.prop_phase == "Liquid")]
    sat = pd.concat([
        pd.DataFrame({"inchi": bt.inchi, "T": bt.value, "P": bt.pressure_kPa}),
        pd.DataFrame({"inchi": vp.inchi, "T": vp.temperature_K, "P": vp.value}),
    ]).dropna()
    sat = sat[~sat.inchi.isin(direct.index)]
    values = {inchi: interpolate_normal_bp(g["T"].to_numpy(), g["P"].to_numpy())
              for inchi, g in sat.groupby("inchi")}
    interp = pd.Series(values, name="boiling_point_K", dtype=float).dropna().to_frame()
    interp["bp_source"] = "interpolated"
    return pd.concat([direct, interp])


def build_training_table(tidy: pd.DataFrame, overrides: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict]:
    """Tidy measurements -> one row per (compound, 5 K temperature bin). Returns (table, report)."""
    report: dict = {"filters": {}, "notes": []}
    tidy = tidy.dropna(subset=["inchi"])

    species, dropped = resolve_species(tidy.inchi.unique())
    report["species_dropped"] = dropped
    if overrides is not None and len(overrides):
        fam = dict(zip(overrides.inchi, overrides.family))
        species["family"] = [fam.get(i, f) for i, f in zip(species.inchi, species.family)]
        report["family_overrides_applied"] = int(species.inchi.isin(fam.keys()).sum())
    tidy = tidy[tidy.inchi.isin(species.inchi)]

    # temperature-dependent liquid properties
    parts = []
    for prop, (col, factor) in LIQUID_TARGETS.items():
        d = tidy[tidy.property == prop]
        counts = {"all_phases": len(d)}
        d = d[d.prop_phase == "Liquid"]
        counts["liquid"] = len(d)
        d = d.dropna(subset=["temperature_K"])
        d = d[d.value > 0]
        counts["has_temperature_and_positive"] = len(d)
        # near-atmospheric, or pressure not stated on a saturation / open-to-air measurement
        near_atm = d.pressure_kPa.between(80, 110)
        implied = d.pressure_kPa.isna() & (d.phases != "Liquid")
        counts["dropped_high_or_low_pressure"] = int((~near_atm & d.pressure_kPa.notna()).sum())
        counts["dropped_pressure_unstated"] = int((d.pressure_kPa.isna() & ~implied).sum())
        d = d[near_atm | implied]
        counts["kept_measurements"] = len(d)
        counts["kept_compounds"] = int(d.inchi.nunique())
        d = d.assign(T=(d.temperature_K / T_BIN_K).round() * T_BIN_K)
        agg = d.groupby(["inchi", "T"]).value.median() * factor
        counts["kept_rows_after_pooling"] = len(agg)
        report["filters"][col] = counts
        parts.append(agg.rename(col))
    wide = pd.concat(parts, axis=1).reset_index().rename(columns={"T": "temperature_K"})

    # boiling point: one value per compound, repeated on each of its rows
    bp = boiling_points(tidy)
    report["boiling_point"] = {"compounds_direct": int((bp.bp_source == "direct").sum()),
                               "compounds_interpolated": int((bp.bp_source == "interpolated").sum())}
    bp_only = bp.index.difference(wide.inchi.unique())
    wide = pd.concat([wide, pd.DataFrame({"inchi": bp_only, "temperature_K": T_REFERENCE_K})], ignore_index=True)
    report["boiling_point"]["compounds_with_no_other_property"] = len(bp_only)
    wide = wide.merge(bp, left_on="inchi", right_index=True, how="left")

    names = tidy.dropna(subset=["name"]).groupby("inchi").name.first()
    out = (wide.merge(species, on="inchi").merge(names, left_on="inchi", right_index=True, how="left")
           .sort_values(["family", "smiles", "temperature_K"]).reset_index(drop=True))
    out = out[["name", "smiles", "family", "temperature_K", *TARGET_COLUMNS, "bp_source", "inchi"]]

    report["rows"] = len(out)
    report["compounds"] = int(out.inchi.nunique())
    report["labels_per_target"] = {c: {"rows": int(out[c].notna().sum()),
                                       "compounds": int(out.loc[out[c].notna(), "inchi"].nunique())}
                                   for c in TARGET_COLUMNS}
    fam = out.groupby("family").agg(rows=("inchi", "size"), compounds=("inchi", "nunique"))
    report["families"] = fam.sort_values("rows", ascending=False).to_dict("index")
    return out, report
