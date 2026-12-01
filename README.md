# Section 8 — a second annotation source (Decagon / TWOSIDES)

This folder holds the code, mappings and results behind Section 8 of the
manuscript *Annotation Determinism, Representation Redundancy and Split
Variance in Drug-Drug Interaction Benchmarks* (IJIES).

Sections 4 to 7 of the manuscript concern the curated DrugBank-derived
benchmark, whose artefacts are in the other folders of this repository.
Section 8 repeats the central tests on a second, independent annotation
source, so that the findings are not a property of one dataset.

## Why this benchmark

On the curated benchmark the side-effect annotations are a deterministic
function of the interaction class: H(target vector | interaction class)
= 0.000000 bits. The obvious objection is that the annotations, not the
task, are at fault. This folder answers that objection with annotations
derived from spontaneous reports rather than from a curated registry.

On this source H(target vector | interaction class) = 10.704 bits, so the
determinism is gone. The collapse under disjoint holdout is not.

## Data

Two inputs are needed and neither is redistributed here.

| Input | Source |
|---|---|
| `ChChSe-Decagon_polypharmacy.csv.gz` | SNAP BioSNAP Decagon, derived from TWOSIDES |
| Drug SMILES | the curated DrugBank-derived benchmark used elsewhere in this repository |

Decagon identifies drugs by PubChem CID; the primary benchmark identifies
them by DrugBank ID. `scripts/map_decagon_to_drugbank.py` joins the two by
the 14-character connectivity layer of the InChIKey, so the match is on
molecular structure and not on a name. It maps 564 of 645 Decagon drugs,
and the two sources share 15,728 ordered pairs. The result is in
`mappings/decagon_drugbank_map.csv`, with a `match_type` column recording
whether each row matched on the full InChIKey or on the skeleton alone.

## Protocols

Three partition protocols, each formed by holding out groups rather than
rows, with pairs that straddle the boundary excluded and counted:

- `random` — pair-level partitioning
- `cold_start` — both drugs unseen in training
- `scaffold` — both Bemis-Murcko scaffolds unseen in training

## Runs

260 runs in total, all pre-registered before any result was seen:

- 160 runs in `results/final_summary.json` — the main study. The `prereg`
  key records the hypotheses and the reserved split seeds as they were
  fixed in advance.
- 100 runs in `results/controls_summary.json` — the randomised controls
  and the scaffold protocol.

Four conditions are compared, and the learned model is judged against the
prevalence baseline rather than against the lookup:

| Condition | Molecular input | Purpose |
|---|---|---|
| `prevalence` | none | predicts the training prevalence of each target; the yardstick |
| `shuffle_within_class` | yes | target vectors permuted within each interaction class |
| `shuffle_full` | yes | target vectors permuted across all pairs |
| `lookup` | none | the training-derived class-to-target table of Section 4 |
| `learned` | yes | the model under test |

## What the runs show

Macro-F1 over supported targets, as reported in Table 6 of the manuscript:

| Protocol | prevalence | within-class permutation | lookup | learned | learned − prevalence |
|---|---|---|---|---|---|
| random | 13.46 | 13.50 | 0.25 | 30.40 | **+16.94** |
| drug-disjoint | 14.39 | 13.65 | 0.12 | 14.29 | **−0.10** |
| scaffold-disjoint | 12.82 | 13.69 | 0.07 | 13.15 | **+0.33** |

Under random partitioning the model beats both controls by a wide margin,
so it is learning something real and pair-specific. Under either disjoint
protocol it does not beat a baseline that sees no chemistry at all.
Table 7 of the manuscript locates that loss by target frequency.

## Reproducing

`notebooks/DDI_Section8_Decagon_full.ipynb` runs the whole thing in one
session, on Kaggle or Colab, CPU only. Cells 1 to 11 build the dataset and
run the main study; cells A to F add the controls and the scaffold
protocol. Attach the two inputs above as datasets; the notebook locates
them by name and detects whether the Decagon file is still gzipped.

Cell 4 asserts H(target vector | interaction class) > 1 bit and stops the
run if it is not, so that the study cannot proceed on a source that turned
out to be as deterministic as the first one.
