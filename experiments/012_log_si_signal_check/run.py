"""012 – Is there ANY learnable structure signal in log10(SI) of the 239 real-SI train molecules? (ceiling check before deep models)
Models: constant, Tanimoto kNN (ECFP4), RandomForest(ECFP+MACCS+RDKit descriptors).  CV: random and scaffold-grouped, 3 seeds.
Metrics on log10(SI): Spearman rho, R^2 vs in-fold mean.  SMILES + train labels only; SI==10000 placeholders excluded.
Run: .venv/bin/python experiments/012_log_si_signal_check/run.py | tee experiments/012_log_si_signal_check/stdout.txt
"""
import warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import KFold, GroupKFold
from sklearn.ensemble import RandomForestRegressor
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator, MACCSkeys, Descriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[2]
tr = pd.read_csv(ROOT / "data/train.csv").rename(columns={"SI VACV": "SI"}); tr = tr[tr.SI != 10000].reset_index(drop=True)
y = np.log10(tr.SI.clip(lower=0.1).values); n = len(y)
mols = [Chem.MolFromSmiles(s) for s in tr.SMILES]
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048); fps = [gen.GetFingerprint(m) for m in mols]
S = np.array([DataStructs.BulkTanimotoSimilarity(f, fps) for f in fps])
X = np.array([np.concatenate([np.array(list(f), dtype=np.int8), np.array(list(MACCSkeys.GenMACCSKeys(m)), dtype=np.int8),
              np.nan_to_num(np.array([d(m) for _, d in Descriptors._descList], dtype=float), posinf=0, neginf=0).clip(-1e6, 1e6)]) for m, f in zip(mols, fps)])
scaf = pd.factorize(pd.Series([MurckoScaffold.MurckoScaffoldSmiles(mol=m) for m in mols]))[0]
rng = lambda sd: np.random.RandomState(sd)
src = pd.factorize((tr.strain.str.lower().str.strip() + "|" + tr.Culture.str.lower().str.strip()))[0]      # source-grouped CV (paper identity used ONLY to build folds, never as a feature)
def splits(kind, sd):
    if kind == "source-grouped": return GroupKFold(5).split(np.arange(n), groups=(rng(sd).permutation(src.max() + 1))[src])
    if kind == "random": return KFold(5, shuffle=True, random_state=sd).split(np.arange(n))
    perm = rng(sd).permutation(scaf.max() + 1); return GroupKFold(5).split(np.arange(n), groups=perm[scaf])
def knn(ti, vi, k=5):
    out = []
    for i in vi:
        s = S[i, ti]; j = np.argsort(-s)[:k]; w = s[j] ** 3 + 1e-6; out.append((w * y[ti][j]).sum() / w.sum())
    return np.array(out)
rows = []
for kind in ("random", "scaffold-grouped", "source-grouped"):
    P = {m: np.zeros(n) for m in ("kNN", "RF")}; B = np.zeros(n)
    for sd in (42, 7, 2024):
        for ti, vi in splits(kind, sd):
            B[vi] += y[ti].mean() / 3; P["kNN"][vi] += knn(ti, vi) / 3
            P["RF"][vi] += RandomForestRegressor(300, min_samples_leaf=2, max_features=0.3, random_state=sd, n_jobs=4).fit(X[ti], y[ti]).predict(X[vi]) / 3
    for m, p in P.items():
        rows.append(dict(cv=kind, model=m, spearman=spearmanr(p, y)[0], R2_vs_mean=1 - np.sum((y - p) ** 2) / np.sum((y - B) ** 2)))
res = pd.DataFrame(rows); res.to_csv(Path(__file__).parent / "cv_results.csv", index=False)
print(f"n={n} real-SI molecules; log10 SI: mean {y.mean():.2f}, std {y.std():.2f}, range {y.min():.1f}..{y.max():.1f}")
print(res.round(3).to_string(index=False))
