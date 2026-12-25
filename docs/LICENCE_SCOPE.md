# What is publicly recorded, and what must be reconstructed

Raw DrugBank-derived data is not redistributed here, in line with its licensing
terms. This file says, item by item, which assignments a reader can check from
this repository alone and which require obtaining the source under its own
licence and rebuilding.

## Publicly recorded — checkable from this repository alone

| Item | Where | How to check |
|---|---|---|
| Record-level split identifiers | `split/*/\{train,calibration,test\}_ids.csv` | row counts and `manifest_sha256` in the same folder's `manifest.json` |
| Hash of each released split file | `split/*/manifest.json` → `manifest_sha256` | `reproduce.py --stage splits` recomputes the SHA-256 of the released CSV and compares |
| Per-draw split hash | `VERIFICATION_3WAY_V2_PUBLIC.zip` → `splits/*/split_audit.json` → `meta.split_sha256` | compare against a rebuilt split |
| Per-draw isolation audit | same `split_audit.json` → `audit` | `overlap_train_val`, `overlap_train_test`, `overlap_val_test`, `isolation_passed` |
| Interaction and side-effect label mappings | repository root and `split/` | hashes in `SHA256SUMS.txt` |
| Per-experiment configurations and seeds | `evidence/*__config.json`, `evidence/*__protocol.json` | read directly |
| Adaptation settings for the two adapted methods | `evidence/mhafr/`, `scripts/autoddi_final/`, `third_party/MHAFR-DDI` | upstream commits and source hashes in `docs/mhafr_source_verification.json` |
| Saved predictions, where recovered | `artifacts/*_predictions.npy`, `artifacts/interaction_test_predictions.npz` | hashes in `SHA256SUMS.txt` |
| Per-run manifests and environment | `VERIFICATION_3WAY_V2_PUBLIC.zip` → `RUN_MANIFEST.json`, `ENVIRONMENT.json`, `per_run.jsonl` | read directly |
| Frozen protocol for the verification experiment | `VERIFICATION_3WAY_V2_PUBLIC.zip` → `PROTOCOL_FROZEN.json` | its recorded SHA-256 and freeze timestamp |
| Manifest of artefacts not retained | `VERIFICATION_3WAY_V2_PUBLIC.zip` → `MISSING_FILES_MANIFEST.csv` | 330 rows, each with its recorded hash |

## Must be reconstructed under the data licence

| Item | Why | How to rebuild |
|---|---|---|
| The source records themselves | not redistributable | obtain under the DrugBank licence |
| The cohort ledger | derived from the source | `reproduce.py --source <file> --stage ledger` regenerates it and checks every count against the manuscript |
| Pair-level assignment files for the verification experiment | withheld under the same terms | rebuild the split by the released record indices, then confirm against `meta.split_sha256` |
| `source_file_sha256` in `split/*/manifest.json` | the hash of the withheld licensed file, not of anything released | can only be confirmed once the source is in hand |
| `side_effects` historical hashes | `train_feature_file_sha256` and `historical_train_rows_sha256` refer to historical feature and molecular manifests, not to a released ids file | as above |

## Train-only descriptor preprocessing

The descriptor preprocessing was fitted on training drugs only. For the
verification experiment this is recorded **per draw**, and
`reproduce.py --stage preprocessing` prints the record:

| Recorded field | Meaning |
|---|---|
| `n_fitting_drugs` | how many drugs the preprocessing was fitted on (673 to 877 across the ten draws) |
| `audit.n_train_drugs` | the training drugs of that draw; equal to `n_fitting_drugs` in all ten |
| `n_features` | the resulting feature count (2,209 to 2,237) |
| `preprocessing_fitted_on` | the string `training drugs only, asserted`, present in all ten draws |

**The fitted arrays themselves were not retained for that experiment.** What is
released is the per-draw record above, which is enough to confirm that the fit
used training drugs only and to check a rebuilt mask's feature count against the
recorded one, but not to recover the exact mask without rebuilding it from the
licensed source.

Preprocessing arrays do survive for **other cohorts** (a `keep` mask over 217
descriptors with 211 retained, imputation medians, scaling parameters, and the
fitted-drug index list). Those arrays index cohorts of 1,180 drugs out of 1,660
and of 1,680 out of 1,706, and therefore match **none** of the ten verification
draws, whose fits used 673 to 877 drugs. Their binding to any numbered table in
the current manuscript is **not established**, and this release does not claim
one. They are not presented here as the masks behind Tables 4, 5, 7 or 8.
