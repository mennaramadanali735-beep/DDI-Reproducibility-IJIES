#!/usr/bin/env python3
"""Commit-level reproduction entry point for the IJIES manuscript.

Regenerates or verifies, from machine-readable records in this repository:

  1. the cohort ledger                  (needs the licensed source file)
  2. the released split hashes          (repository only)
  3. the train-only descriptor record   (repository only)
  4. the table -> evidence map          (repository only)

Stage 1 needs the DrugBank-derived source file, which is NOT redistributed
here. Obtain it under its own licence and pass --source. Every other stage
runs from this repository alone.

Usage
-----
    python reproduce.py                          # stages 2-4
    python reproduce.py --source merged_dataset_final.csv   # all stages
    python reproduce.py --stage splits           # one stage
    python reproduce.py --json out.json          # also write a machine-readable report

Exit status is 0 when every check in the stages that ran passed, 1 otherwise.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VERIFICATION_ZIP = ROOT / "VERIFICATION_3WAY_V2_PUBLIC.zip"
COLD86_ZIP = ROOT / "DDI_ColdStart_86_Inherited_v1.zip"

# the 86-target cohort, as summary.json inside COLD86_ZIP records it
COLD86_EXPECTED = {
    "retained_records": 110531,
    "added_train_records": 5,
    "source_valid_records": 191798,
    "train_records": 78741,
    "calibration_records": 13894,
    "test_records": 17896,
}

# --------------------------------------------------------------------------
# expected values, as reported in the manuscript
# --------------------------------------------------------------------------
LEDGER_EXPECTED = {
    "source_records": 191808,
    "multilabel_directed_pairs": 289,
    "ledger_records": 191519,
    "source_drugs": 1706,
    "interaction_labels": 86,
    "self_pairs": 0,
    "blank_drug_ids": 0,
}

# manuscript table -> what reproduces it, and at which evidence level.
# Level A: recomputed here from raw predictions.
# Level B: re-aggregated from archived per-seed records; no fresh inference.
# Level C: carried over from archived summaries; neither recomputed nor re-aggregated.
TABLE_MAP = [
    # current no., caption fragment (as printed in the manuscript),
    #   evidence level, released record that produces it
    ("1",  "Cohort ledger",
     "A", "stage 'ledger' of this script, from the licensed source file"),
    ("2",  "Annotation determinism over 191,785 records",
     "A", "notebooks/ determinism audit"),
    ("3",  "Exact-set correctness, development and confirmation",
     "A", "VERIFICATION_3WAY_V2_PUBLIC.zip -> per_cell_per_draw.csv"),
    ("4",  "Paired contrasts on exact-set correctness",
     "A", "VERIFICATION_3WAY_V2_PUBLIC.zip -> recompute_all.py, from per_cell_per_draw.csv"),
    ("5",  "The four registered contrasts",
     "A", "VERIFICATION_3WAY_V2_PUBLIC.zip -> paired_contrasts.csv"),
    ("6",  "Accuracy under disjoint holdout, seeds 42, 43, 44",
     "B", "results/table9.csv, aggregated from archived per-seed metric files"),
    ("7",  "Training-seed vs between-draw deviation, five draws",
     "A", "VERIFICATION_3WAY_V2_PUBLIC.zip -> uncertainty_all_metrics.csv"),
    ("8",  "Training-seed vs between-draw deviation, test partition",
     "A", "VERIFICATION_3WAY_V2_PUBLIC.zip -> uncertainty_comparable_20.csv"),
    ("9",  "Side-effect prediction under three protocols (86 targets)",
     "?", "cohort in DDI_ColdStart_86_Inherited_v1.zip, but its per-seed run "
          "records are NOT in this repository"),
    ("10", "Learned model minus prevalence baseline (86 targets)",
     "A", "DDI_ColdStart_86_Inherited_v1.zip -> class_support_86.csv"),
]


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Report:
    """Collects check results and prints them as they happen."""

    def __init__(self) -> None:
        self.stages: dict[str, dict] = {}
        self.failures: list[str] = []

    def stage(self, name: str) -> dict:
        self.stages[name] = {"checks": [], "skipped": None}
        print(f"\n{'=' * 72}\n{name}\n{'=' * 72}")
        return self.stages[name]

    def check(self, stage: str, label: str, got, expected=None, ok=None) -> bool:
        if ok is None:
            ok = (got == expected)
        self.stages[stage]["checks"].append(
            {"label": label, "got": got, "expected": expected, "ok": bool(ok)}
        )
        mark = "OK  " if ok else "FAIL"
        if expected is None:
            print(f"  [{mark}] {label}: {got}")
        else:
            print(f"  [{mark}] {label}: {got}   (expected {expected})")
        if not ok:
            self.failures.append(f"{stage}: {label}")
        return bool(ok)

    def note(self, stage: str, text: str) -> None:
        self.stages[stage].setdefault("notes", []).append(text)
        print(f"  --   {text}")

    def skip(self, stage: str, reason: str) -> None:
        self.stages[stage]["skipped"] = reason
        print(f"  --   SKIPPED: {reason}")


# --------------------------------------------------------------------------
# stage 1: cohort ledger  (requires the licensed source file)
# --------------------------------------------------------------------------
def stage_ledger(rep: Report, source: Path | None) -> None:
    st = rep.stage("STAGE 1 - cohort ledger")
    if source is None:
        rep.skip(
            "STAGE 1 - cohort ledger",
            "no --source given. The DrugBank-derived source file is not redistributed "
            "in this repository; obtain it under its own licence and pass --source.",
        )
        return
    if not source.exists():
        rep.skip("STAGE 1 - cohort ledger", f"source file not found: {source}")
        return

    rep.note("STAGE 1 - cohort ledger", f"source sha256 {sha256_file(source)}")

    import pandas as pd  # imported late so stages 2-4 need no pandas

    df = pd.read_csv(source)
    need = {"Drug1_ID", "Drug2_ID", "Y"}
    missing = need - set(df.columns)
    if missing:
        rep.skip("STAGE 1 - cohort ledger", f"source lacks columns {sorted(missing)}")
        return

    s = "STAGE 1 - cohort ledger"
    rep.check(s, "source records", len(df), LEDGER_EXPECTED["source_records"])

    drugs = sorted(set(df.Drug1_ID.dropna()) | set(df.Drug2_ID.dropna()))
    rep.check(s, "distinct drugs", len(drugs), LEDGER_EXPECTED["source_drugs"])
    rep.check(s, "distinct interaction labels", int(df.Y.nunique()),
              LEDGER_EXPECTED["interaction_labels"])

    blank = int(df.Drug1_ID.isna().sum() + df.Drug2_ID.isna().sum())
    rep.check(s, "blank drug identifiers", blank, LEDGER_EXPECTED["blank_drug_ids"])

    self_pairs = int((df.Drug1_ID == df.Drug2_ID).sum())
    rep.check(s, "self pairs", self_pairs, LEDGER_EXPECTED["self_pairs"])

    # a directed pair carrying more than one interaction label is merged once
    per_pair = df.groupby(["Drug1_ID", "Drug2_ID"]).Y.nunique()
    multi = per_pair[per_pair > 1]
    rep.check(s, "directed pairs with >1 label", int(len(multi)),
              LEDGER_EXPECTED["multilabel_directed_pairs"])
    rep.note(s, f"maximum labels on one directed pair: {int(per_pair.max())}")

    ledger = len(df) - int(len(multi))
    rep.check(s, "ledger records (source - merged)", ledger,
              LEDGER_EXPECTED["ledger_records"])


# --------------------------------------------------------------------------
# stage 2: released split hashes  (repository only)
# --------------------------------------------------------------------------
def _split_files(sub: Path) -> dict[str, Path]:
    out = {}
    for name in ("train", "calibration", "test"):
        f = sub / f"{name}_ids.csv"
        if f.exists():
            out[name] = f
    return out


def stage_splits(rep: Report) -> None:
    s = "STAGE 2 - released split hashes"
    rep.stage(s)
    base = ROOT / "split"
    if not base.exists():
        rep.skip(s, "split/ not found")
        return

    for sub in sorted(p for p in base.iterdir() if p.is_dir()):
        man_path = sub / "manifest.json"
        if not man_path.exists():
            rep.check(s, f"{sub.name}: manifest.json", "absent", "present", ok=False)
            continue
        man = json.loads(man_path.read_text())
        files = _split_files(sub)

        if "splits" in man:
            for name, rec in man["splits"].items():
                f = files.get(name)
                if f is None:
                    rep.check(s, f"{sub.name}/{name}: ids file", "absent", "present", ok=False)
                    continue
                rows = sum(1 for _ in f.open()) - 1
                rep.check(s, f"{sub.name}/{name}: rows", rows, rec.get("rows"))
                recorded = rec.get("manifest_sha256")
                if recorded:
                    rep.check(s, f"{sub.name}/{name}: released-file sha256",
                              sha256_file(f)[:16] + "...", recorded[:16] + "...")
                if rec.get("source_file_sha256"):
                    rep.note(s, f"{sub.name}/{name}: source_file_sha256 is the hash of the "
                                "withheld licensed file and cannot be checked from this "
                                "repository alone")
        else:
            # side_effects uses a flat schema
            rep.note(s, f"{sub.name}: flat manifest schema (no 'splits' key); "
                        f"keys {sorted(man)[:6]}")
            f = files.get("train")
            recorded = man.get("train_molecular_manifest_sha256") or \
                       man.get("train_feature_file_sha256")
            if f is not None and man.get("train_rows"):
                rows = sum(1 for _ in f.open()) - 1
                rep.check(s, f"{sub.name}/train: rows", rows, man["train_rows"])
            if recorded:
                rep.note(s, f"{sub.name}: recorded hash {recorded[:16]}... refers to the "
                            "historical feature or molecular manifest, not to a released "
                            "ids file; it cannot be checked from this repository alone")


# --------------------------------------------------------------------------
# stage 3: train-only descriptor record  (repository only)
# --------------------------------------------------------------------------
def stage_preprocessing(rep: Report) -> None:
    s = "STAGE 3 - train-only descriptor record"
    rep.stage(s)
    if not VERIFICATION_ZIP.exists():
        rep.skip(s, f"{VERIFICATION_ZIP.name} not found")
        return

    z = zipfile.ZipFile(VERIFICATION_ZIP)
    audits = sorted(n for n in z.namelist() if n.endswith("split_audit.json"))
    if not audits:
        rep.skip(s, "no split_audit.json in the verification package")
        return

    rep.note(s, "Per draw, the verification experiment records the number of drugs the "
                "preprocessing was fitted on, the resulting feature count, and an "
                "assertion that only training drugs were used. The fitted arrays "
                "themselves were not retained.")
    print(f"\n  {'draw':<26} {'grouping':<10} {'fit drugs':>9} {'features':>9}  fitted on")
    print(f"  {'-'*26} {'-'*10} {'-'*9} {'-'*9}  {'-'*31}")

    n_ok = 0
    for n in audits:
        d = json.loads(z.read(n))
        draw = n.split("/")[-2]
        fit = d.get("n_fitting_drugs")
        feats = d.get("n_features")
        on = d.get("preprocessing_fitted_on", "")
        train_drugs = d.get("audit", {}).get("n_train_drugs")
        print(f"  {draw:<26} {d.get('meta',{}).get('grouping',''):<10} "
              f"{str(fit):>9} {str(feats):>9}  {on}")
        if fit is not None and fit == train_drugs and on.startswith("training drugs only"):
            n_ok += 1

    rep.check(s, "draws whose preprocessing is recorded as fitted on training drugs only",
              n_ok, len(audits))

    # any released preprocessing arrays?
    arrays = sorted(p for p in ROOT.rglob("feature_preprocessing.npz"))
    if not arrays:
        rep.note(s, "No feature_preprocessing.npz is released in this repository. "
                    "See docs/LICENCE_SCOPE.md for what is recorded instead.")
    for p in arrays:
        try:
            import numpy as np
            a = np.load(p, allow_pickle=True)
            keep = a["keep"] if "keep" in a.files else None
            tn = a["train_nodes"] if "train_nodes" in a.files else None
            rep.note(s, f"{p.relative_to(ROOT)}: descriptors kept "
                        f"{int(keep.sum()) if keep is not None else '?'}"
                        f"/{keep.size if keep is not None else '?'}, "
                        f"fitted on {len(tn) if tn is not None else '?'} drugs indexed "
                        f"0..{int(tn.max()) if tn is not None else '?'}")
        except Exception as exc:  # pragma: no cover
            rep.note(s, f"{p.relative_to(ROOT)}: could not be read ({exc})")


# --------------------------------------------------------------------------
# stage 3b: the 86-target cohort  (repository only)
# --------------------------------------------------------------------------
def stage_cold86(rep: Report) -> None:
    import re as _re
    s = "STAGE 3b - 86-target cohort"
    rep.stage(s)
    if not COLD86_ZIP.exists():
        rep.skip(s, f"{COLD86_ZIP.name} not found")
        return
    z = zipfile.ZipFile(COLD86_ZIP)
    names = [n for n in z.namelist() if not n.endswith("/")]
    rep.check(s, "files in the package", len(names), None, ok=len(names) > 0)

    if "summary.json" not in z.namelist():
        rep.check(s, "summary.json", "absent", "present", ok=False)
        return
    d = json.loads(z.read("summary.json"))
    by = d.get("by_split", {})
    rep.check(s, "retained records", d.get("retained_records"),
              COLD86_EXPECTED["retained_records"])
    rep.check(s, "added train records", d.get("added_train_records"),
              COLD86_EXPECTED["added_train_records"])
    rep.check(s, "source valid records", d.get("source_valid_records"),
              COLD86_EXPECTED["source_valid_records"])
    for part, key in (("train", "train_records"),
                      ("calibration", "calibration_records"),
                      ("test", "test_records")):
        rep.check(s, f"{part} records", by.get(part, {}).get("records"),
                  COLD86_EXPECTED[key])
    tot = sum(by.get(p, {}).get("records", 0)
              for p in ("train", "calibration", "test"))
    rep.check(s, "train + calibration + test", tot,
              COLD86_EXPECTED["retained_records"])

    # nothing in a released package may carry licensed drug identifiers
    leaked = [n for n in names if _re.search(rb"\bDB\d{5}\b", z.read(n))]
    rep.check(s, "files carrying licensed drug identifiers", len(leaked), 0)
    if leaked:
        rep.note(s, f"offending files: {', '.join(leaked)}")

    rep.note(s, "summary.json records training_executed = "
                f"{d.get('training_executed')}; this package holds the cohort and "
                "its partitions, not per-seed results.")


# --------------------------------------------------------------------------
# stage 4: table -> evidence map  (repository only)
# --------------------------------------------------------------------------
def stage_tables(rep: Report) -> None:
    s = "STAGE 4 - table to evidence map"
    rep.stage(s)
    print(f"\n  {'no.':>4} {'lvl':>3}  {'table':<52} released record")
    print(f"  {'-'*4} {'-'*3}  {'-'*52} {'-'*58}")
    for new, title, lvl, route in TABLE_MAP:
        print(f"  {new:>4} {lvl:>3}  {title:<52} {route}")
    rep.note(s, "Level A: recomputed from raw predictions.  "
                "Level B: re-aggregated from archived per-seed records, no fresh "
                "inference.  '?': producing record not located in this repository.")
    rep.note(s, "The scripts under scripts/ still carry the pre-revision table "
                "numbering (8 to 13). The one established correspondence is "
                "results/table9.csv -> current Table 6; read the others from the "
                "record bindings above, not from the script names.")
    levels = {lvl for _, _, lvl, _ in TABLE_MAP}
    unbound = [n for n, _, lvl, _ in TABLE_MAP if lvl == "?"]
    rep.check(s, "tables whose producing record is located in this repository",
              len(TABLE_MAP) - len(unbound), len(TABLE_MAP))
    b_only = [n for n, _, lvl, _ in TABLE_MAP if lvl == "B"]
    rep.note(s, f"Tables that can only be re-aggregated, not recomputed (level B): "
                f"{', '.join(b_only) if b_only else 'none'}")
    if unbound:
        many = len(unbound) > 1
        rep.note(s, f"Table{'s' if many else ''} whose producing record is NOT in this "
                    f"repository: {', '.join(unbound)}. "
                    f"{'They belong' if many else 'It belongs'} to the 86-target study. "
                    "Its cohort and partitions are released, but the per-seed results of "
                    "its three protocols are held outside this release; the manuscript "
                    "states this rather than describing the release as complete.")


# --------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, default=None,
                    help="path to the licensed DrugBank-derived source CSV (stage 1 only)")
    ap.add_argument("--stage", action="append",
                    choices=["ledger", "splits", "preprocessing", "cold86", "tables"],
                    help="run only these stages (repeatable); default: all")
    ap.add_argument("--json", type=Path, default=None,
                    help="also write a machine-readable report to this path")
    args = ap.parse_args(argv)

    stages = args.stage or ["ledger", "splits", "preprocessing", "cold86", "tables"]
    rep = Report()

    print(f"repository root : {ROOT}")
    print(f"stages          : {', '.join(stages)}")

    if "ledger" in stages:
        stage_ledger(rep, args.source)
    if "splits" in stages:
        stage_splits(rep)
    if "preprocessing" in stages:
        stage_preprocessing(rep)
    if "cold86" in stages:
        stage_cold86(rep)
    if "tables" in stages:
        stage_tables(rep)

    n_checks = sum(len(v["checks"]) for v in rep.stages.values())
    print(f"\n{'=' * 72}")
    if rep.failures:
        print(f"FAILED: {len(rep.failures)} of {n_checks} checks")
        for f in rep.failures:
            print(f"   - {f}")
    else:
        print(f"PASSED: all {n_checks} checks in the stages that ran")
    skipped = [k for k, v in rep.stages.items() if v["skipped"]]
    if skipped:
        print(f"skipped stages: {len(skipped)} ({', '.join(skipped)})")
    print("=" * 72)

    if args.json:
        args.json.write_text(json.dumps(
            {"root": str(ROOT), "stages": rep.stages, "failures": rep.failures},
            indent=1, ensure_ascii=False))
        print(f"report written to {args.json}")

    return 1 if rep.failures else 0


if __name__ == "__main__":
    sys.exit(main())
