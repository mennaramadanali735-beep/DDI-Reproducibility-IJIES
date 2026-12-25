# Which record produces which table

Each row names the current manuscript table, the evidence level behind it, and
the released record that produces it. `reproduce.py --stage tables` prints the
same table and fails if any producing record is absent from this repository.

| Table | Caption fragment | Level | Released record |
|---|---|---|---|
| 1 | Cohort ledger | A | `reproduce.py --stage ledger`, from the licensed source file |
| 2 | Annotation determinism over 191,785 records | A | `notebooks/`, determinism audit |
| 3 | Exact-set correctness, development and confirmation | A | `VERIFICATION_3WAY_V2_PUBLIC.zip` → `per_cell_per_draw.csv` |
| 4 | Paired contrasts on exact-set correctness | A | `VERIFICATION_3WAY_V2_PUBLIC.zip` → `recompute_all.py`, from `per_cell_per_draw.csv` |
| 5 | The four registered contrasts | A | `VERIFICATION_3WAY_V2_PUBLIC.zip` → `paired_contrasts.csv` |
| 6 | Accuracy under disjoint holdout, seeds 42, 43, 44 | **B** | `results/table9.csv`, aggregated from archived per-seed metric files |
| 7 | Training-seed vs between-draw deviation, five draws | A | `VERIFICATION_3WAY_V2_PUBLIC.zip` → `uncertainty_all_metrics.csv` |
| 8 | Training-seed vs between-draw deviation, test partition | A | `VERIFICATION_3WAY_V2_PUBLIC.zip` → `uncertainty_comparable_20.csv` |
| 9 | Side-effect prediction under three protocols (86 targets) | — | **not located in this repository** |
| 10 | Learned model minus prevalence baseline (86 targets) | — | **not located in this repository** |

## Evidence levels

- **A** — recomputed here from raw predictions.
- **B** — re-aggregated from archived per-seed records. **No fresh inference was
  run.** Table 6 is the only table at this level: its ten settings were
  aggregated from the original per-seed metric files with sample standard
  deviation (`ddof=1`); no rounded manuscript value was substituted. It cannot
  be recomputed from predictions, because the per-run prediction arrays for
  those settings were not retained.
- **—** — the producing record is not in this repository.

## Tables 9 and 10

These belong to the 86-target multilabel study. Their per-run records are not in
this repository, so `reproduce.py --stage tables` fails until they are added.
This is stated rather than worked around: the numbers in the manuscript for
those two tables rest on records held outside this release.

## A caution about the script names

The scripts under `scripts/` still carry the **pre-revision** table numbering,
which ran to 13. `scripts/reproduce_tables_8_to_13.py` writes `results/table8.csv`
through `results/table13.csv` under those old numbers.

Only one correspondence between the old and the current numbering is
established from the records themselves:

- `results/table9.csv` (ten settings, seeds 42–44) → **current Table 6**

For every other table, read the binding from the table above, which is derived
from the content of each record, and **not** from the script file names. The old
`results/table11.csv` and `results/table12.csv` hold the joint-scoring figures
and the 3,216 / 56 / 905 / 213 outcome counts that the manuscript reports in its
joint-and-annotation section rather than in a numbered table.
