"""Parser tests run on two real files copied unchanged from the NIST ThermoML archive."""
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from rdkit import Chem

from coolml.thermoml import (build_training_table, classify_family, interpolate_normal_bp,
                             parse_report, resolve_species)

FIX = Path(__file__).parent / "fixtures" / "thermoml"


def rows(name):
    return list(parse_report(ET.parse(FIX / f"{name}.xml").getroot(), Counter()))


def test_parses_pure_compound_file():
    r = rows("molten_lead")
    assert [x["value"] for x in r] == [16.2, 17.0, 17.6]
    assert [x["temperature_K"] for x in r] == [620.3, 678.1, 729.5]
    assert all(x["pressure_kPa"] == 101.325 and x["prop_phase"] == "Liquid" for x in r)
    assert r[0]["property"] == "Thermal conductivity, W/m/K" and r[0]["inchi"] == "InChI=1S/Pb"
    assert r[0]["doi"] == "10.1007/s10765-007-0182-2" and r[0]["uncertainty"] == 1.0


def test_skips_mixture_datasets():
    assert rows("sulfolane_mixture") == []


@pytest.mark.parametrize("smiles,family", [
    ("CCCCCC", "alkane"), ("C1CCCCC1", "alkane"), ("CCO", "alcohol"), ("OCCO", "polyol"),
    ("COCCO", "glycol_ether"), ("CCOCC", "ether"), ("CC(C)=O", "carbonyl"), ("CC(=O)OCC", "ester"),
    ("CC(=O)O", "carboxylic_acid"), ("Cc1ccccc1", "aromatic_hydrocarbon"), ("C=CCC", "unsaturated_hydrocarbon"),
    ("FC(F)(F)C(F)(F)C(F)(F)F", "perfluoro"), ("COC(F)(F)C(F)(F)F", "hydrofluoro"),
    ("C[Si](C)(C)O[Si](C)(C)C", "siloxane"), ("ClCCl", "halogenated"), ("CCN", "amine"),
    ("CC=O", "carbonyl"), ("COC=O", "ester"), ("COC(=O)OC", "ester"), ("CC#N", "nitrile"), ("CN(C)C=O", "amide"), ("C1CCSC1", "other_heteroatom"),
])
def test_family_rules(smiles, family):
    assert classify_family(Chem.MolFromSmiles(smiles)) == family


def test_species_filter_drops_ions_and_carbon_free():
    inchis = ["InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3",            # ethanol: kept
              "InChI=1S/Pb", "InChI=1S/H2O/h1H2",              # no carbon
              "InChI=1S/C2H4O2.Na/c1-2(3)4;/h1H3,(H,3,4);/q;+1/p-1",  # sodium acetate: salt
              "InChI=1S/CH3NO2/c1-2(3)4/h1H3"]                 # nitromethane: neutral, kept
    species, dropped = resolve_species(inchis)
    assert sorted(species.family) == ["alcohol", "nitro"]
    assert dropped == {"unparseable": 0, "charged_or_multifragment": 1, "no_carbon": 2}


def test_bp_interpolation_only_between_bracketing_points():
    # points on an exact ln P = A - B/T line with normal boiling point 350 K
    B = 4000.0
    T = np.array([330.0, 345.0, 356.0, 370.0])
    P = 101.325 * np.exp(-B * (1 / T - 1 / 350.0))
    assert interpolate_normal_bp(T, P) == pytest.approx(350.0, abs=1e-6)
    assert np.isnan(interpolate_normal_bp(T[:2], P[:2]))        # all below 1 atm: no extrapolation
    assert np.isnan(interpolate_normal_bp([300.0, 400.0], [5.0, 900.0]))  # bracket too wide


def test_build_pools_repeats_converts_units_and_filters_pressure():
    eth, hexane = "InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3", "InChI=1S/C6H14/c1-3-5-6-4-2/h3-6H2,1-2H3"
    def m(inchi, prop, value, T=None, P=None, phase="Liquid", phases="Liquid"):
        return dict(doi="x", inchi=inchi, name="n", property=prop, prop_phase=phase, phases=phases,
                    value=value, temperature_K=T, pressure_kPa=P, uncertainty=None)
    tidy = pd.DataFrame([
        m(eth, "Viscosity, Pa*s", 0.0010, 298.15, 101.3),
        m(eth, "Viscosity, Pa*s", 0.0012, 299.0, 100.0),      # same 5 K bin, another paper
        m(eth, "Viscosity, Pa*s", 0.0050, 298.15, 50000.0),   # high pressure: dropped
        m(eth, "Viscosity, Pa*s", 0.00001, 298.15, 101.3, phase="Gas"),  # gas: dropped
        m(eth, "Normal boiling temperature, K", 351.4, phases="Gas|Liquid"),
        m(hexane, "Normal boiling temperature, K", 341.9, phases="Gas|Liquid"),
    ])
    table, report = build_training_table(tidy)
    e = table[table.inchi == eth]
    assert len(e) == 1 and e.temperature_K.iloc[0] == 300.0
    assert e.viscosity_mPa_s.iloc[0] == pytest.approx(1.1)      # median, in mPa*s
    assert e.boiling_point_K.iloc[0] == 351.4 and e.family.iloc[0] == "alcohol"
    h = table[table.inchi == hexane]                            # boiling point only: one reference row
    assert len(h) == 1 and h.temperature_K.iloc[0] == 298.15 and np.isnan(h.viscosity_mPa_s.iloc[0])
    assert report["filters"]["viscosity_mPa_s"]["dropped_high_or_low_pressure"] == 1
