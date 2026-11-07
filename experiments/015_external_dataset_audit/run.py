"""015 - Audit of the externally collected dataset (data/vacv-si-dataset/) before any modelling use.
Checks: structure validity, leakage against test molecules (by InChIKey), overlap/agreement with the
organizers' train, label-convention consistency, the 'inactive' rows, censoring, assay metadata, units.
NEVER reads test.csv's CC50_uM / IC50_uM_VACV columns (usecols is explicit).
Run: .venv/bin/python experiments/015_external_dataset_audit/run.py | tee experiments/015_external_dataset_audit/stdout.txt
"""
import warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.inchi import MolToInchiKey
RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[2]; D = ROOT / "data/vacv-si-dataset"

rd = pd.read_csv(D / "vacv_si_train_ready.csv")
full = pd.read_csv(D / "vacv_si_dataset.csv")
tr = pd.read_csv(ROOT / "data/train.csv").rename(columns={"SI VACV": "SI"})
te = pd.read_csv(ROOT / "data/test.csv", usecols=["index", "SMILES"])     # restricted columns deliberately not read

print("=" * 100); print("1. SIZE / STRUCTURE VALIDITY")
for nm, d in (("train_ready", rd), ("full", full)):
    m = [Chem.MolFromSmiles(s) if isinstance(s, str) else None for s in d.smiles]
    print(f"  {nm:12s} rows {len(d):5d} | SMILES parse ok {sum(x is not None for x in m):5d} | unique inchikey {d.inchikey.nunique():5d}")
    d["_mol"] = m
rd_ok = rd[rd._mol.notna()].copy()

print("=" * 100); print("2. LEAKAGE CHECK vs TEST MOLECULES (the claim: zero overlap)")
tk = []
for s in te.SMILES:
    m = Chem.MolFromSmiles(s)
    tk.append(MolToInchiKey(m) if m else None)
te["ik"] = tk
te_keys = set(k for k in tk if k); te_skel = set(k.split("-")[0] for k in te_keys)
print(f"  test molecules {len(te)} | valid inchikeys {len(te_keys)}")
for nm, d in (("train_ready", rd), ("full", full)):
    k = set(d.inchikey.dropna()); sk = set(x.split('-')[0] for x in k)
    print(f"  {nm:12s} exact-InChIKey overlap with test: {len(k & te_keys):4d} | skeleton (stereo-insensitive) overlap: {len(sk & te_skel):4d}")

print("=" * 100); print("3. OVERLAP WITH THE ORGANIZERS' TRAIN (how much is genuinely new?)")
trk = []
for s in tr.SMILES:
    m = Chem.MolFromSmiles(s); trk.append(MolToInchiKey(m) if m else None)
tr["ik"] = trk; tr_keys = set(k for k in trk if k)
rk = set(rd.inchikey.dropna())
print(f"  organizers' train unique molecules {len(tr_keys)} | train_ready unique {len(rk)}")
print(f"  shared {len(rk & tr_keys)} | NEW molecules in train_ready {len(rk - tr_keys)}")
print(f"  rows in train_ready whose source == organizers_train: {(rd.source=='organizers_train').sum()}")

print("=" * 100); print("4. LABEL CONVENTION")
print("  organizers' train: missing IC50 -> SI values", sorted(tr.SI[tr.IC50_uM_VACV.isna()].unique()))
print("  organizers' train: missing CC50 -> SI values", sorted(tr.SI[tr.CC50_uM.isna()].unique()))
inact = rd[rd.pairing == "inactive"]
print(f"  train_ready 'inactive' rows: {len(inact)} | ic50_um all == 10000: {(inact.ic50_um==10000).all()} | si all == 0: {(inact.si==0).all()}")
print("  where do the 'inactive' rows come from?"); print(inact.source.value_counts().to_string())
print("  ... of these, how many have a REAL measured cc50?", inact.cc50_um.notna().sum())
print("  ic50_censored among inactive:", int(inact.ic50_censored.sum()), "/", len(inact))
nz = rd[rd.si > 0]
chk = ((nz.cc50_um / nz.ic50_um - nz.si).abs() / nz.si < 0.01)
print(f"  si == cc50/ic50 within 1% on the {len(nz)} rows with si>0: {chk.sum()}/{len(nz)}")

print("=" * 100); print("5. TARGET DISTRIBUTION - do we finally get high-SI compounds?")
act = rd[rd.si > 0]
print(f"  rows si>0 {len(act)} | si==0 {int((rd.si==0).sum())}")
for q in (0.5, 0.75, 0.9, 0.95, 0.99, 1.0):
    print(f"    si quantile {q:4.2f}: {act.si.quantile(q):12.1f}")
for thr in (100, 500, 1000, 2000, 5000):
    n_new = act[(act.si > thr) & (~act.inchikey.isin(tr_keys))].inchikey.nunique()
    print(f"    unique NEW molecules with si > {thr:5d}: {n_new:4d}   (organizers' train has {(tr.SI[tr.SI!=10000] > thr).sum()})")
print(f"  potent compounds: ic50 < 1 uM -> {int((act.ic50_um<1).sum())} rows; ic50 < 0.1 uM -> {int((act.ic50_um<0.1).sum())} rows")

print("=" * 100); print("6. METADATA COVERAGE / CENSORING / UNITS")
for c in ("cell_line", "strain", "doi", "assay_description"):
    print(f"  {c:18s} present in train_ready: {rd[c].notna().sum():5d}/{len(rd)}  ({100*rd[c].notna().mean():.0f}%)")
print("  pairing:"); print(rd.pairing.value_counts().to_string())
print("  cell_line top:"); print(rd.cell_line.value_counts().head(8).to_string())
print("  censored flags: ic50", int(rd.ic50_censored.sum()), "| cc50", int(rd.cc50_censored.sum()))
print("  concentration sanity (uM): ic50 min %.2g max %.2g | cc50 min %.2g max %.2g"
      % (rd.ic50_um.min(), rd.ic50_um.max(), rd.cc50_um.min(), rd.cc50_um.max()))
print("  duplicate (inchikey, doi, cell_line) rows:", int(rd.duplicated(subset=["inchikey","doi","cell_line"]).sum()))
d2 = rd[rd.si>0].groupby("inchikey").si.agg(["count","min","max"]).query("count>1")
if len(d2):
    sp = (np.log10(d2["max"]) - np.log10(d2["min"]))
    print(f"  molecules measured more than once (si>0): {len(d2)} | median log10 spread {sp.median():.2f} | >1 decade apart: {(sp>1).sum()}")

print("=" * 100); print("7. AGREEMENT WITH THE ORGANIZERS ON SHARED MOLECULES (si>0 both sides)")
mer = rd[rd.si>0].merge(tr[(tr.SI!=10000)&(tr.SI>0)][["ik","SI"]], left_on="inchikey", right_on="ik")
if len(mer):
    lr = np.log10(mer.si) - np.log10(mer.SI)
    print(f"  {len(mer)} row pairs | median log10(ours/organizers) {lr.median():+.2f} | within 3x: {(lr.abs()<np.log10(3)).mean()*100:.0f}% | >30x apart: {(lr.abs()>np.log10(30)).sum()}")
