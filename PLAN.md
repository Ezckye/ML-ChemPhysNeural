# Neural network plan

Source: the "ML and neural network plan" and "Dossier and ML plan" tabs of the team Google Doc.
Decision taken on 2026-11-13: build **both input modes on one shared skeleton**.

## 1. What is being built

Four models, cheapest first. Each starts only after the previous one has been beaten or validated on held-out data.

| Model | Molecule mode (dielectric fluids, two-phase) | Formulation mode (water-glycol, single-phase) | Status in this repo |
| :- | :- | :- | :- |
| Mean baseline | Predict the training mean | Same | Runs |
| M0 tabular | Gradient-boosted trees on RDKit descriptors + temperature | Trees on pH, glycol fraction, inhibitor level, water purity, temperature | Runs |
| M1 property network | Message-passing graph network, 3–5 layers, width 128–256, one head per property, mean + variance out | Small fully connected network, mean + variance out | MLP runs for both modes; graph network is a stub |
| M2 scalar engineering surrogate | Fully connected, 4 × 256; fluid properties + geometry + flow + heat load in; heat transfer coefficient, pressure drop, dry-out limit out | Same network, single-phase solver | Not started (needs solver sweeps) |
| M3 field surrogate | Fourier neural operator or MeshGraphNet | Same | Optional; only if a customer needs fields |

The two modes differ only in the featurizer (how a row becomes numbers) and, later, in the M1 architecture. Everything else is shared.

## 2. Shared skeleton

```
CSV ──► featurizer ──► Dataset(X, y, groups) ──► group split ──► scalers ──► model ──► metrics
        (per mode)      y has NaN where a          70/15/15       fit on       mean / trees /   MAE per property,
                        label is missing           by family      train only   MLP × 5 seeds    90% range coverage
```

| Piece | File | Rule from the doc it enforces |
| :- | :- | :- |
| Featurizers | `src/coolml/featurize.py` | One function per mode, same output type |
| Split | `src/coolml/split.py` | Split by chemical or formulation family, never at random |
| Scaling | `src/coolml/scaling.py` | Standardize inputs and targets; log-transform viscosity, vapour pressure, pressure drop; fit on train only |
| Models | `src/coolml/models.py` | Trees for M0; MLP with masked Gaussian negative log-likelihood; five seeds |
| Metrics | `src/coolml/metrics.py` | MAE per property; coverage of the stated 90% range |
| Runner | `src/coolml/train.py` | Test split stays closed unless `--open-test` is passed |

## 3. Training settings (starting points, not tuned)

- AdamW, learning rate 0.001 with cosine decay, batch size 64, early stopping on validation loss.
- Five seeds per network; report the mean prediction, and combine predicted variance with seed disagreement.
- Hyperparameter search capped at 20–50 trials, scored on validation only.
- M2: 2,000–5,000 solver runs by Latin hypercube sampling; stop when the error-versus-data curve flattens.

## 4. Experiments, in order

1. M0 against the mean baseline, both modes. If trees cannot beat the mean, the data is the problem.
2. M1 structure-only against M0.
3. M1 with simulation descriptors (UMA molecular dynamics) against M1 structure-only. **Week 10 go or no-go.**
4. M2 against the solver, then against published correlations.
5. Linked M1 → M2 against measured device data, with 200–1,000 property samples per candidate and conformal calibration.
6. Ablations: remove one input group at a time.

## 5. Next steps

| # | Step | Blocked on |
| :- | :- | :- |
| 1 | ~~Replace the synthetic molecule CSV with ThermoML records~~ Done, see section 9 | Chemistry still to review the family labels and pick the ~30 target fluids |
| 2 | Find or rule out public mixture data for formulation mode | Open question in the doc; nothing found yet |
| 3 | Run experiment 1 on real data | Steps 1 and 2 |
| 4 | Write the M1 graph network (`pip install -e ".[graph]"`) | Step 3 passing |
| 5 | Read the UMA licence and request checkpoint access | A team member must accept the gated licence themselves |
| 6 | Choose a solver and one cold plate geometry for M2 | Physics |

## 6. Open questions carried over from the doc

- ~~How many usable records each target property has in the NIST archive after cleaning.~~ Answered in section 9.
- Whether public mixture data exists for the formulation variables.
- Which property blocks fluid qualification most often (sets the target list).
- Acceptance thresholds: set from the customer's tolerance.
- Formulation mode: is inhibitor chemistry an input, or only its level? The synthetic fixture makes corrosion depend on the inhibitor package, which the model cannot see, so it scores badly on corrosion by construction.
- No open experimental data was found for dielectric fluids boiling in cold plates; dielectric constant and flash point data were not covered.

## 7. Failure modes to guard against

- Leakage: the same compound or close isomers on both sides of a split. The family split and `tests/test_core.py` cover the first; isomers need care when families are assigned.
- Unit and condition mismatches in archive data.
- Extrapolation beyond the training temperature or composition range.
- A surrogate inherits its solver's errors; only experiment exposes them.

## 8. What is not real yet

- No conformal calibration yet, so the 90% ranges the MLP reports are uncalibrated.
- The optional extras in `pyproject.toml` (`graph`, `atomic`, `fields`) have never been installed or checked on Python 3.13.

Everything in `data/synthetic/` is generated by `scripts/make_synthetic.py` from made-up formulas. It exists to prove the pipeline runs. No number from it means anything about real fluids.

## 9. ThermoML data (built 2026-11-14)

`scripts/build_thermoml.py` reads the NIST ThermoML archive (`ThermoML.v2020-09-30.tgz`, checksum verified) and writes `data/processed/molecule_thermoml.csv`. Train on it with `configs/molecule_thermoml.yaml`. Every count below is also in `data/processed/molecule_thermoml_report.json`.

**Usable records after cleaning** (pure compounds, liquid phase, near-atmospheric pressure as defined below, repeats pooled into 5 K bins by median):

| Target | Compounds | Rows | Note |
| :- | -: | -: | :- |
| Density | 957 | 8,157 | |
| Viscosity | 510 | 4,617 | Archive unit is Pa·s; converted to mPa·s |
| Boiling point | 440 | 3,552 | 220 compounds from direct records, 220 interpolated from saturation data |
| Thermal conductivity | 129 | 1,078 | |
| Dielectric constant | 71 | 468 | The doc listed this as not found; the archive has some |

Total: 1,133 compounds, 9,387 rows. Flash point is not in the archive. Heat of vaporization has 678 raw liquid records and is not loaded yet.

**What was dropped:** 2,075 charged or multi-fragment species (mostly ionic liquids and salts), 60 with no carbon, 2 unparseable; 2 of the archive's XML files do not parse. Measurements with a stated pressure outside 80–110 kPa are dropped, which removes about three quarters of the density and thermal conductivity records and half the viscosity records.

**Rules to know about:**

- Pressure: a record is kept if its stated pressure is 80–110 kPa, or if no pressure is stated and the measurement is on the saturation line or open to air. That second group is 1,548 density, 491 viscosity and 366 thermal conductivity raw records. Saturated liquid well above its boiling point is not near-atmospheric (the lowest density in the table is 2-methylpropane at 410 K, 244 kg/m3), so this rule needs tightening before those rows are trusted.
- Boiling point is one value per compound, repeated on each of its rows. Interpolated values come from ln P against 1/T between the two saturation points that bracket 101.325 kPa, both within 50–200 kPa; nothing is extrapolated. Checked on the 98 compounds that have both a direct record and saturation data: median difference 0.09 K, 90th percentile 0.8 K, worst 10.1 K.
- A compound with only a boiling point gets a single row at 298.15 K (135 compounds).
- **Family labels are provisional.** They come from a fixed-order functional-group rule list in `src/coolml/thermoml.py` (22 families; the largest, esters, holds 23% of rows). Chemistry should review them. Override any compound by adding `data/family_overrides.csv` with columns `inchi,family` and rebuilding. Positional and stereo isomers share a family under these rules, but functional-group isomers do not (propylene glycol is a polyol, 2-methoxyethanol a glycol ether), and related families can land on opposite sides of a split.

**Formulation mode:** the archive holds binary water + glycol data for density (908 ethylene glycol points, 611 propylene glycol) and viscosity (302 and 264), with smaller amounts of speed of sound, surface tension and heat capacity. Thermal conductivity is thin (19 and 25 points) and so is dielectric constant (35 and 28). Only two-component datasets were counted, so anything with a third component such as an inhibitor is not in these numbers; no property named for pH or corrosion appeared in the binary counts. These records are counted but not loaded.

**First run on real data** (`configs/molecule_thermoml.yaml`, one split seed, test split unopened, ranges uncalibrated):

Split by rows: 5,752 train / 1,374 validation / 2,261 test (61 / 15 / 24%; whole families cannot hit 70/15/15 exactly). Validation families: carbonyl, hydrofluoro, polyol, unsaturated hydrocarbon.

| Validation MAE | Boiling point, K | Viscosity, mPa·s | Thermal conductivity, W/m/K | Dielectric constant | Density, kg/m3 |
| :- | -: | -: | -: | -: | -: |
| Mean baseline | 89.1 | 2,126 | 0.048 | 4.62 | 228 |
| Trees (M0) | 37.2 | 2,133 | 0.039 | 11.4 | 105 |
| MLP, 5 seeds | 30.3 | 2,103 | 0.035 | 4.57 | 90 |

What this shows:

- Trees and the MLP beat the mean on boiling point, thermal conductivity and density, so experiment 1 passes for those three.
- Viscosity MAE in mPa·s is meaningless here: the validation set contains polyols up to 527,000 mPa·s (d-Panthenol), and a handful of those set the number. Report viscosity error in log units before judging it.
- Dielectric constant has 257 training rows. Trees are worse than the mean and the MLP only matches it, so by the doc's own rule the data is the problem for that target.
- Boiling point is repeated on every temperature row of a compound, so its error is weighted by row count and the prediction can vary with the temperature input.
