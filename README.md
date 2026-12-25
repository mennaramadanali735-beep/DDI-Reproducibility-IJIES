# DDI-Reproducibility-IJIES

Artefacts for the manuscript **Annotation Determinism, Molecular Representation
Utility and Split-Induced Uncertainty in Drug-Drug Interaction Benchmarks**,
submitted to the *International Journal of Intelligent Engineering and Systems*
(IJIES).

The paper audits one curated DrugBank-derived drug-drug interaction benchmark
and the evaluation protocols applied to it. It reports six findings, and this
repository holds the evidence behind each of them. No new data were collected,
and raw DrugBank-derived data is not redistributed here.

## Start here

| If you want to | Go to |
|---|---|
| Re-derive the verification results yourself | `VERIFICATION_3WAY_V2_PUBLIC.zip`, then `recompute_all.py` inside it |
| See which experiment supports which table | `results/reproduction_status.json` and Section 10 of the manuscript |
| Check an artefact's integrity | `SHA256SUMS.txt` at the repository root |
| Read the second annotation source study | `section8_decagon/README.md` |
| See what is deliberately absent | `docs/REMAINING_ITEMS.md`, and the manifest inside the verification package |

## The verification package

`VERIFICATION_3WAY_V2_PUBLIC.zip` is the evidence package for the three-way
verification experiment reported in Sections 5.6 and 7.5. It is self-contained:
376 artefacts, each carrying a recorded SHA-256, with a manifest of 330 further
artefacts that were not retained. (`PACKAGE_MANIFEST.csv` lists 706 rows: 376
retained and 330 marked `ABSENT/`. The archive holds 377 file entries, the extra
one being `PACKAGE_MANIFEST.csv` itself, which is not an artefact of the run.)

The experiment partitions drugs seventy/fifteen/fifteen by canonical structure,
selects the checkpoint and the decision threshold on one held-out partition, and
reads the second once, after both are frozen. Its configuration, its four
contrasts, the outcome predicted for each and its decision rules were serialised
and hashed **before any model trained**: `PROTOCOL_FROZEN.json`, SHA-256
`b29b22c688e597e65a8ed47de05378ee8e07ef1df3c500d2c2a1d7b5b256facb`, frozen
2026-12-14T10:40:00Z.

110 distinct models were trained across ten grouping-specific draws. The summary
file carries 130 records because 20 trainings serve both experimental arms and
were reused rather than repeated; the duplicate records are bit-identical.

### Reproducing the reported numbers

```bash
unzip VERIFICATION_3WAY_V2_PUBLIC.zip -d verification
cd verification
python3 -I recompute_all.py
```

No training is required and no GPU is needed. The script reads
`original_run_files/per_run_summary.csv` and recomputes the run accounting, the
four registered contrasts with Student-t intervals and both sign readings, and
both uncertainty tables. `RECOMPUTATION_OUTPUT.txt` in the package is that
script's output as run, exit status 0.

It reproduces:

| Quantity | Value |
|---|---|
| Original vs rewired bonds, molecular only | +10.39 ± 1.92 |
| Fingerprint only vs molecular only, message passing off in both | +8.49 ± 3.75 |
| Message passing vs none, molecular only | +3.81 ± 2.79 |
| Fingerprint only vs fingerprint and molecular | +0.56 ± 3.28 |
| Comparable split-uncertainty cases | 18 of 20, ratios to 6.79 |
| Expanded post-hoc analysis | 40 of 45, ratios to 12.70 |

Three of the four registered predictions were supported. One was not: message
passing within the molecular branch, registered as showing no demonstrable
effect, kept its sign in all five draws. The manuscript reports that failure and
withdraws the interpretation it had rested on.

### Two copies of the notebook

`DDI_Verification_3way.ipynb` carries the code with its comments, docstrings and
printed messages in English, with its outputs cleared.
`DDI_Verification_3way_EXECUTED.ipynb` is the notebook as it actually ran, with
its outputs retained; its comments are in Arabic, the language they were written
in. The recorded outputs were not translated, because rewriting the output of an
executed run would misrepresent it. Translation touched comments, docstrings and
printed messages only: no expression, threshold, seed, metric or control-flow
statement differs between the two files.

## Evidence levels

The manuscript classifies every result, and the classification is not a formality.

- **Level A** — recomputed from raw predictions and ground truth against
  hash-verified files. Covers the determinism result, the topology study's nine
  prediction arrays, the both-drugs-unseen predictions, the adapted MHAFR-DDI and
  AutoDDI predictions, and the data accounting.
- **Level B** — archived per-run metrics without prediction bytes sufficient for
  independent recomputation. Covers the factorial of Section 5 in both runs, the
  split-variance study of Section 7, the Decagon study of Section 8, and **the
  three-way verification experiment**.
- **Level C** — a single archived artefact without replication.

The verification experiment is level B rather than level A because its 110
validation prediction arrays, 110 test prediction arrays and 110 checkpoints were
not retained. They are listed individually, with their recorded hashes, in
`MISSING_FILES_MANIFEST.csv` inside the package. An executed notebook and a
verified checkpoint manifest do not close that gap, and recovering the arrays
would require rerunning all 110 trainings, which is not warranted.

## What is not here, and why

Raw DrugBank-derived data is not redistributed, in line with its licensing
terms. The split identifiers, label mappings, per-run metrics, training
histories, threshold sweeps, split audits and label-support tables carry no
pair-level drug content and are released in full. `docs/SPLIT_IDENTIFIERS.md`
describes how to reconstruct the dataset from the source.

The pair-level assignment files of the verification experiment are withheld for
the same reason. Each `split_audit.json` carries the split hash, which is
sufficient to verify that a reconstructed split matches the one used.

`docs/REMAINING_ITEMS.md` lists the historical artefacts that could not be
recovered. The manuscript states each withdrawn claim with its reason rather
than omitting it.

## Repository layout

```
artifacts/          prediction arrays, per-seed metrics, checkpoint selection records
docs/               provenance reports, split identifier documentation, open items
environments/       recorded environments for each experiment and upstream method
evidence/           per-experiment configurations, protocols and evaluation specs
notebooks/          executed notebooks for the historical experiments
results/            recomputed tables and reproduction status
scripts/            recomputation, validation and upstream-method runners
section8_decagon/   the second annotation source study (its own README)
split/              partition identifiers at record level
third_party/        upstream method sources, unmodified
```

## Citation

Cite the manuscript. The commit reference used in the paper is recorded in its
Section 3.5 and in its Code and data availability statement.
