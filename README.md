# ML-ChemPhysNeural

Coolant property models for two input modes on one shared pipeline. The plan is in [PLAN.md](PLAN.md).

**The data in `data/synthetic/` is made up.** It only proves the code runs.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e .
```

In VS Code: open this folder, install the recommended extensions, and pick `.venv` as the interpreter.

## Run

```bash
.venv/bin/python -m coolml.train --config configs/molecule.yaml
.venv/bin/python -m coolml.train --config configs/formulation.yaml
.venv/bin/python -m pytest -q
```

The same runs are in the VS Code Run and Debug menu. Add `--open-test` to score the held-out test split; do that once, at the end.

## Real data: NIST ThermoML

`data/processed/molecule_thermoml.csv` is built from the NIST ThermoML archive (NIST open licence). Train on it:

```bash
.venv/bin/python -m coolml.train --config configs/molecule_thermoml.yaml
```

To rebuild it, download `ThermoML.v2020-09-30.tgz` from <https://data.nist.gov/od/id/mds2-2422> into `data/raw/thermoml/`, then:

```bash
.venv/bin/python scripts/build_thermoml.py --reparse
```

The family labels in that file are provisional; see section 9 of [PLAN.md](PLAN.md).

## Using other data

Put a CSV in `data/raw/` (git-ignored) with a `family` column and one column per target, then point `data:` in the config at it. Molecule mode needs a `smiles` column; formulation mode needs the columns listed under `featurizer` in its config. Leave a target cell empty where no measurement exists.
