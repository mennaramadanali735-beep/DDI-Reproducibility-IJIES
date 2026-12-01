# -*- coding: utf-8 -*-
"""
Maps the 645 Decagon/TWOSIDES drugs (PubChem CIDs) onto the 1,706 DrugBank
drugs of merged_dataset_final.csv, by molecular structure rather than by any
identifier cross-reference.

Run this on Kaggle or Colab (needs internet + rdkit). Then upload the file
it writes, decagon_drugbank_map.csv, back into the chat.

Inputs expected in the working directory (or edit the two paths below):
    drugbank_smiles.csv   drugbank_id,smiles      (1,706 rows, supplied)
    decagon_cids.txt      one PubChem CID per line (645 rows, supplied)

Why match on structure: DrugBank IDs and PubChem CIDs have no offline
cross-reference, and the same substance can carry several CIDs (salts,
hydrates, stereoisomer entries). The first 14 characters of an InChIKey are
the connectivity layer, so matching on them joins the same molecular skeleton
across both sources while ignoring salt form and stereochemistry. Both the
full key and the skeleton match are recorded so the stricter subset can be
used later if wanted.
"""

import csv, json, time, urllib.request, urllib.error, collections

DRUGBANK_SMILES = "drugbank_smiles.csv"
DECAGON_CIDS    = "decagon_cids.txt"
OUT             = "decagon_drugbank_map.csv"

PUBCHEM = ("https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/"
           "{cids}/property/InChIKey,Title/JSON")
BATCH, PAUSE, RETRIES = 100, 0.25, 4


def inchikeys_from_smiles(path):
    """DrugBank ID -> (full InChIKey, 14-char skeleton). Invalid SMILES skipped."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem.inchi import MolToInchiKey
    RDLogger.DisableLog("rdApp.*")
    out, bad = {}, 0
    for row in csv.DictReader(open(path)):
        mol = Chem.MolFromSmiles(row["smiles"])
        if mol is None:
            bad += 1
            continue
        try:
            key = MolToInchiKey(mol)
        except Exception:
            bad += 1
            continue
        if key:
            out[row["drugbank_id"]] = (key, key[:14])
        else:
            bad += 1
    print(f"DrugBank: {len(out)} InChIKeys, {bad} unparseable")
    return out


def fetch(url):
    for attempt in range(RETRIES):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            if e.code in (503, 504) and attempt < RETRIES - 1:
                time.sleep(2 ** attempt)
                continue
            raise
        except Exception:
            if attempt < RETRIES - 1:
                time.sleep(2 ** attempt)
                continue
            raise


def inchikeys_from_pubchem(path):
    """PubChem CID -> (full InChIKey, skeleton, title)."""
    cids = [l.strip() for l in open(path) if l.strip()]
    out = {}
    for i in range(0, len(cids), BATCH):
        chunk = cids[i:i + BATCH]
        data = fetch(PUBCHEM.format(cids=",".join(chunk)))
        for p in data.get("PropertyTable", {}).get("Properties", []):
            key = p.get("InChIKey")
            if key:
                out[str(p["CID"])] = (key, key[:14], p.get("Title", ""))
        print(f"  PubChem {min(i + BATCH, len(cids))}/{len(cids)}")
        time.sleep(PAUSE)
    print(f"PubChem: {len(out)} of {len(cids)} CIDs returned an InChIKey")
    return out


def main():
    db = inchikeys_from_smiles(DRUGBANK_SMILES)
    pc = inchikeys_from_pubchem(DECAGON_CIDS)

    by_full = collections.defaultdict(list)
    by_skel = collections.defaultdict(list)
    for dbid, (full, skel) in db.items():
        by_full[full].append(dbid)
        by_skel[skel].append(dbid)

    rows, exact, skeleton, ambiguous = [], 0, 0, 0
    for cid, (full, skel, title) in sorted(pc.items(), key=lambda x: int(x[0])):
        hits = by_full.get(full) or by_skel.get(skel) or []
        how = "exact" if by_full.get(full) else ("skeleton" if hits else "none")
        if len(hits) > 1:
            ambiguous += 1
        if how == "exact":
            exact += 1
        elif how == "skeleton":
            skeleton += 1
        rows.append({
            "pubchem_cid": cid,
            "stitch_id": "CID" + cid.zfill(9),
            "pubchem_title": title,
            "inchikey": full,
            "drugbank_id": hits[0] if hits else "",
            "n_drugbank_candidates": len(hits),
            "match_type": how,
        })

    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    matched = exact + skeleton
    print(f"\nwrote {OUT}")
    print(f"  matched {matched} of {len(pc)} Decagon drugs "
          f"({exact} exact InChIKey, {skeleton} skeleton only)")
    print(f"  {ambiguous} CIDs matched more than one DrugBank id "
          f"(first kept; n_drugbank_candidates records this)")
    print(f"  {len(pc) - matched} Decagon drugs have no counterpart in your set")


if __name__ == "__main__":
    main()
