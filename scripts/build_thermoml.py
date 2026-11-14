"""Build the molecule-mode training CSV from the NIST ThermoML archive.

    .venv/bin/python scripts/build_thermoml.py            # reuse the parsed table if present
    .venv/bin/python scripts/build_thermoml.py --reparse  # re-read the .tgz (about 30 s)

Needs data/raw/thermoml/ThermoML.v2020-09-30.tgz (see README). Writes:
    data/raw/thermoml/pure_measurements.csv.gz   every pure-compound measurement (git-ignored)
    data/processed/molecule_thermoml.csv         training table
    data/processed/molecule_thermoml_report.json counts at every filter
"""
import argparse
import csv
import gzip
import json
from collections import Counter
from pathlib import Path

import pandas as pd

from coolml.thermoml import TIDY_COLUMNS, build_training_table, iter_archive

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "thermoml"
TGZ = RAW / "ThermoML.v2020-09-30.tgz"
TIDY = RAW / "pure_measurements.csv.gz"
STAGE1 = RAW / "stage1_summary.json"
OUT = ROOT / "data" / "processed"
OVERRIDES = ROOT / "data" / "family_overrides.csv"   # optional: columns inchi,family


def stage1() -> None:
    mix, skipped, survey, n = Counter(), [], Counter(), 0
    with gzip.open(TIDY, "wt", newline="") as f:
        w = csv.DictWriter(f, fieldnames=TIDY_COLUMNS)
        w.writeheader()
        for row in iter_archive(str(TGZ), mix, skipped):
            w.writerow(row)
            survey[(row["property"], row["prop_phase"])] += 1
            n += 1
    STAGE1.write_text(json.dumps({
        "pure_rows": n,
        "unparseable_files": skipped,
        "pure_property_phase_counts": [[p, ph, c] for (p, ph), c in survey.most_common()],
        "water_glycol_binary_points": [[g, p, c] for (g, p), c in mix.most_common()],
    }, indent=1))
    print(f"stage 1: {n} pure-compound measurements, {len(skipped)} unparseable files")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reparse", action="store_true")
    args = ap.parse_args()
    if args.reparse or not TIDY.exists():
        stage1()

    overrides = pd.read_csv(OVERRIDES) if OVERRIDES.exists() else None
    table, report = build_training_table(pd.read_csv(TIDY), overrides)
    s1 = json.loads(STAGE1.read_text())
    report["archive"] = {"file": TGZ.name, "pure_measurements": s1["pure_rows"],
                         "unparseable_files": s1["unparseable_files"],
                         "water_glycol_binary_points": s1["water_glycol_binary_points"]}
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "molecule_thermoml.csv", index=False)
    (OUT / "molecule_thermoml_report.json").write_text(json.dumps(report, indent=1))

    print(f"rows {report['rows']}, compounds {report['compounds']}")
    print("species dropped:", report["species_dropped"])
    print("boiling point:", report["boiling_point"])
    for col, c in report["filters"].items():
        print(f"{col}: {c}")
    print("labels per target:", report["labels_per_target"])
    print("families (rows, compounds):")
    for fam, c in report["families"].items():
        print(f"  {fam:<24}{c['rows']:>7}{c['compounds']:>6}")


if __name__ == "__main__":
    main()
