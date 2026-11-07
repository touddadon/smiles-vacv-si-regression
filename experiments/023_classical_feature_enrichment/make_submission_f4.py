"""023b – Build the F4 submission, as an EXPLICIT post-hoc override of 023's gate (team decision).
F4 scored 1.784 on the source-grouped outlier-excluded headline vs F0's 1.711: a 4.3% gain, short of the declared
5% threshold, so run.py wrote no file.  F4 is NOT disqualified (it gains on both CV schemes, no divergence), it is
sub-gate.  This script refits F4 on all 1366 pool rows and scores the test set.  Prediction recorded in the README
before submitting: 1.57-1.68e6 (current best 1,621,044), i.e. most likely indistinguishable.
Run: .venv/bin/python experiments/023_classical_feature_enrichment/make_submission_f4.py | tee experiments/023_classical_feature_enrichment/stdout_f4.txt
"""
import warnings, pickle, hashlib; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
import lightgbm as lgb
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator, MACCSkeys, Descriptors, rdMolDescriptors
from rdkit.Chem.inchi import MolToInchiKey
from rdkit.Avalon import pyAvalonTools
RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[2]; OUT = Path(__file__).resolve().parent; CACHE = ROOT / ".cache"
SEEDS = (42, 7, 2024)
W_V2, W_STRICT, W_RELAXED = 1.0, 1.0, 0.5
POIS = dict(objective="poisson", n_estimators=400, learning_rate=0.05, num_leaves=15, min_child_samples=10,
            feature_fraction=0.3, bagging_fraction=0.8, bagging_freq=1, verbose=-1, n_jobs=8)
F4 = ["ecfp", "maccs", "desc", "ecfp_cnt", "ap", "tt", "rdkfp", "avalon", "extra"]

mg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
ap_gen = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=2048)
tt_gen = rdFingerprintGenerator.GetTopologicalTorsionGenerator(fpSize=2048)
rk_gen = rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=2048)
def blocks(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None: return None
    o = {"ecfp": np.array(list(mg.GetFingerprint(m)), dtype=np.int8),
         "maccs": np.array(list(MACCSkeys.GenMACCSKeys(m)), dtype=np.int8),
         "desc": np.nan_to_num(np.array([d(m) for _, d in Descriptors._descList], dtype=float), posinf=0, neginf=0).clip(-1e6, 1e6),
         "ecfp_cnt": np.array(mg.GetCountFingerprintAsNumPy(m), dtype=np.float32),
         "ap": np.array(list(ap_gen.GetFingerprint(m)), dtype=np.int8),
         "tt": np.array(list(tt_gen.GetFingerprint(m)), dtype=np.int8),
         "rdkfp": np.array(list(rk_gen.GetFingerprint(m)), dtype=np.int8),
         "avalon": np.array(list(pyAvalonTools.GetAvalonFP(m, nBits=1024)), dtype=np.int8)}
    ex = []
    for fn, n in ((rdMolDescriptors.CalcAUTOCORR2D, 192), (rdMolDescriptors.BCUT2D, 8), (rdMolDescriptors.MQNs_, 42)):
        try: v = np.array(fn(m), dtype=float)
        except Exception: v = np.zeros(n)
        if v.shape[0] != n: v = np.resize(v, n)
        ex.append(np.nan_to_num(v, posinf=0, neginf=0).clip(-1e6, 1e6))
    o["extra"] = np.concatenate(ex); return o
def build(smiles, tag):
    cf = CACHE / f"feat023_{tag}_{hashlib.sha1('|'.join(smiles).encode()).hexdigest()[:14]}.pkl"
    if cf.exists(): return pickle.load(open(cf, "rb"))
    rows = [blocks(s) for s in smiles]
    dims = {k: len(next(r[k] for r in rows if r is not None)) for k in F4}
    B = {k: np.zeros((len(smiles), dims[k]), dtype=np.float32) for k in F4}; ok = np.zeros(len(smiles), bool)
    for i, r in enumerate(rows):
        if r is None: continue
        ok[i] = True
        for k in F4: B[k][i] = r[k]
    pickle.dump((B, ok), open(cf, "wb")); return B, ok

v2 = pd.read_csv(ROOT / "data/train_v2.csv").rename(columns={"SI VACV": "SI"})
ext = pd.read_csv(ROOT / "data/vacv-si-dataset/vacv_si_train_ready.csv")
ext = ext[ext.pairing.isin(["strict", "relaxed_cell_line", "inactive"])].copy()
ext = ext.groupby(["inchikey", "doi", "cell_line", "pairing"], dropna=False, as_index=False).agg(
    smiles=("smiles", "first"), si=("si", "median"))
v2["ik"] = [MolToInchiKey(Chem.MolFromSmiles(s)) if Chem.MolFromSmiles(s) else None for s in v2.SMILES]
ext = ext[~ext.inchikey.isin(set(pd.Series(v2.ik).dropna()))].reset_index(drop=True)
v2["w"] = W_V2; ext["w"] = np.where(ext.pairing == "relaxed_cell_line", W_RELAXED, W_STRICT)
ext = ext.rename(columns={"smiles": "SMILES", "si": "SI"})
pool = pd.concat([v2[["SMILES", "SI", "w"]], ext[["SMILES", "SI", "w"]]], ignore_index=True)
NV = len(v2); y = pool.SI.values.astype(float); W = pool.w.values
Bp, okp = build(list(pool.SMILES), "pool")
Xp = np.hstack([Bp[k] for k in F4])
te = pd.read_csv(ROOT / "data/test.csv", usecols=["index", "SMILES"])
Bt, okt = build(list(te.SMILES), "test")
Xt = np.hstack([Bt[k] for k in F4])
cap = float(y[:NV].max())
print(f"pool {Xp.shape} | test {Xt.shape} | cap {cap:.0f} | unparsed test rows {int((~okt).sum())}")
pred = np.mean([np.clip(lgb.LGBMRegressor(random_state=sd, **POIS).fit(Xp, y, sample_weight=W).predict(Xt), 0.0, cap)
                for sd in SEEDS], axis=0)
pred = np.where(okt, pred, y[:NV].mean())
b18 = pd.read_csv(ROOT / "experiments/018_ad_capped_poisson/submission_018_capped.csv")["SI VACV"].values
print("\n  F4  : mean %7.1f median %6.1f max %8.1f sigma %7.1f  E[p^2] %9.0f  rows>1000 %d"
      % (pred.mean(), np.median(pred), pred.max(), pred.std(), (pred ** 2).mean(), int((pred > 1000).sum())))
print("  018 : mean %7.1f median %6.1f max %8.1f sigma %7.1f  E[p^2] %9.0f  rows>1000 %d   (LB 1,621,044)"
      % (b18.mean(), np.median(b18), b18.max(), b18.std(), (b18 ** 2).mean(), int((b18 > 1000).sum())))
print("  correlation between the two submissions: %.3f" % np.corrcoef(pred, b18)[0, 1])
Et, Et2 = 323.3793, 2123511.05353
print("\n  implied LB if its correlation matches 018's 0.597: %.0f" % (Et2 - 2*(0.597*pred.std()*np.sqrt(Et2-Et**2) + Et*pred.mean()) + (pred**2).mean()))
pd.DataFrame({"index": te["index"], "SI VACV": pred}).to_csv(OUT / "submission_023_f4.csv", index=False)
print("\nwrote submission_023_f4.csv")
