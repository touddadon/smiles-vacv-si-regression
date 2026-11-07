"""018 - Applicability-domain cap for 017's Poisson regressor, validated inside CV.
Derives from 017.  017's gate passed (headline 1.711x) but its TEST predictions reach 33,996 while its CV
predictions never exceeded ~1,900: 9 test rows sit 18x beyond any validated regime and carry 2.24e6 of MSE risk
on a 597-row metric whose entire current best is 1.81e6.  Mechanism: CV evaluates v2 molecules (whose neighbours
are v2-like, max SI 36067 but phosphonates only to 117), while test molecules have near-neighbours among the
potent external nucleoside phosphonates (SI to 50,000) - a regime CV never scored.

This script (a) measures the distribution of INDIVIDUAL (per-fold, per-seed) OOF predictions so the validated
range is a measured quantity rather than an eyeball, and (b) re-scores 017's Poisson config under three caps to
confirm the cap is a no-op on validated data.  Cap levels declared here before running: 2500, 5000, no cap.
Everything else is identical to 017/016 (pool, folds, leakage guard, weights, evaluation on v2's 320 rows).
Run: .venv/bin/python experiments/018_ad_capped_poisson/run.py | tee experiments/018_ad_capped_poisson/stdout.txt
"""
import warnings, pickle, hashlib; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.model_selection import KFold, GroupKFold
from rdkit import Chem, RDLogger
from rdkit.Chem.inchi import MolToInchiKey
RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[2]; OUT = Path(__file__).resolve().parent
CACHE = ROOT / ".cache"
SEEDS = (42, 7, 2024); NFOLD = 5
CAPS = [2500.0, 5000.0, np.inf]
W_V2, W_STRICT, W_RELAXED = 1.0, 1.0, 0.5
LGB_BASE = dict(n_estimators=400, learning_rate=0.05, num_leaves=15, min_child_samples=10,
                feature_fraction=0.3, bagging_fraction=0.8, bagging_freq=1, verbose=-1, n_jobs=8)
KW = dict(objective="poisson")

v2 = pd.read_csv(ROOT / "data/train_v2.csv").rename(columns={"SI VACV": "SI"})
ext = pd.read_csv(ROOT / "data/vacv-si-dataset/vacv_si_train_ready.csv")
ext = ext[ext.pairing.isin(["strict", "relaxed_cell_line", "inactive"])].copy()
ext = ext.groupby(["inchikey", "doi", "cell_line", "pairing"], dropna=False, as_index=False).agg(
    smiles=("smiles", "first"), si=("si", "median"))
def ikey(s):
    m = Chem.MolFromSmiles(s); return MolToInchiKey(m) if m else None
v2["ik"] = v2.SMILES.map(ikey)
v2["skel"] = v2.ik.map(lambda k: k.split("-")[0] if isinstance(k, str) else None)
ext["skel"] = ext.inchikey.map(lambda k: k.split("-")[0] if isinstance(k, str) else None)
ext = ext[~ext.inchikey.isin(set(v2.ik.dropna()))].reset_index(drop=True)
ext["w"] = np.where(ext.pairing == "relaxed_cell_line", W_RELAXED, W_STRICT); v2["w"] = W_V2
ext = ext.rename(columns={"smiles": "SMILES", "si": "SI"})
pool = pd.concat([v2[["SMILES", "SI", "skel", "w"]], ext[["SMILES", "SI", "skel", "w"]]], ignore_index=True)
NV, NP = len(v2), len(pool)
cf = CACHE / f"feat_016_{hashlib.sha1('|'.join(pool.SMILES).encode()).hexdigest()[:16]}.pkl"
X, S, scaf = pickle.load(open(cf, "rb"))
y = pool.SI.values.astype(float); W = pool.w.values; skel = pool.skel.values
src_id = pd.factorize(v2.strain.str.lower().str.strip() + "|" + v2.Culture.str.lower().str.strip())[0]
rng = lambda sd: np.random.RandomState(sd)
def splits(kind, sd):
    if kind == "random": return KFold(NFOLD, shuffle=True, random_state=sd).split(np.arange(NV))
    g = scaf[:NV] if kind == "scaffold-grouped" else src_id
    gg = pd.factorize(pd.Series(g))[0]; perm = rng(sd).permutation(gg.max() + 1)
    return GroupKFold(NFOLD).split(np.arange(NV), groups=perm[gg])
def train_rows(v2_train, va):
    bad = set(skel[va]) - {None}
    return np.array(list(v2_train) + [i for i in range(NV, NP) if skel[i] not in bad], dtype=int)

rows = []; allraw = []
for kind in ("random", "scaffold-grouped", "source-grouped"):
    P = {c: np.zeros(NV) for c in CAPS}; C = np.zeros(NV); raw = []
    for sd in SEEDS:
        for a, b in splits(kind, sd):
            v2_tr, va = np.asarray(a), np.asarray(b); hard = float(y[v2_tr].max())
            m = lgb.LGBMRegressor(random_state=sd, **LGB_BASE, **KW)
            ti = train_rows(v2_tr, va)
            pr = np.clip(m.fit(X[ti], y[ti], sample_weight=W[ti]).predict(X[va]), 0.0, hard)
            raw.append(pr)                                              # INDIVIDUAL fold predictions
            C[va] += y[v2_tr].mean() / len(SEEDS)
            for cap in CAPS: P[cap][va] += np.minimum(pr, cap) / len(SEEDS)
    raw = np.concatenate(raw); allraw.append((kind, raw))
    out_i = int(np.argmax(y[:NV])); keep = np.arange(NV) != out_i
    bk = float(np.mean((y[:NV][keep] - C[keep]) ** 2)); b = float(np.mean((y[:NV] - C) ** 2))
    for cap in CAPS:
        mse = float(np.mean((y[:NV] - P[cap]) ** 2)); mk = float(np.mean((y[:NV][keep] - P[cap][keep]) ** 2))
        rows.append(dict(cv=kind, cap=cap, mse=mse, ratio=b / mse, mse_no_outlier=mk, ratio_no_outlier=bk / mk,
                         n_clipped=int((raw > cap).sum()), max_pred=float(P[cap].max())))
print("=== distribution of INDIVIDUAL OOF predictions (what CV actually validated) ===")
for kind, raw in allraw:
    print("  %-17s n=%d  p99 %8.1f  p99.9 %8.1f  max %9.1f  | above 2500: %d  above 5000: %d"
          % (kind, len(raw), *np.percentile(raw, [99, 99.9]), raw.max(), int((raw > 2500).sum()), int((raw > 5000).sum())))
R = pd.DataFrame(rows); R.to_csv(OUT / "cv_results.csv", index=False)
print("\n=== does the cap cost anything on validated data? (ratio = const/model) ===")
print(R.round(3).to_string(index=False))
h = R[R.cv == "source-grouped"].set_index("cap")
print("\nHEADLINE (source-grouped, outlier excluded):")
for cap in CAPS: print("  cap %-8s %.3f x   (clipped %d of %d OOF predictions)"
                       % (cap, h.loc[cap, "ratio_no_outlier"], h.loc[cap, "n_clipped"], len(allraw[2][1])))
