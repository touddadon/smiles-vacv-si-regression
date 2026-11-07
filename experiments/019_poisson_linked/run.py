"""019 - 017's ranking + 016's mean calibration: Poisson/Tweedie regression PLUS an inner-OOF linear link,
with 018's applicability-domain cap.  Derives from 016 (link), 017 (losses), 018 (cap).

WHY.  017's Poisson/Tweedie models rank far better than 016's hurdle (headline 1.711 vs 1.210) but their mean
prediction is ~43 in CV and 80 on test (after the 018 cap) against a target mean of 213 (train) / 323 (LB probes).
MSE = Var(t-p) + (E[t]-E[p])^2, so that bias is paid in full: decomposing against 007's probe moments, the capped
Poisson would need a raw-scale correlation of 0.398 to match 016's realised 1,811,387, while 016 itself only
achieved 0.343 - i.e. better ranking, worse expected score.  016's hurdle avoided this because it ended in a
linear link `a + b*p` fitted on INNER out-of-fold predictions against raw v2 SI (it chose a=144, b=1.72).
017 simply has no such step.  This experiment adds it.

A-PRIORI SANITY CRITERION (new, derived from the bias^2 term above, not from any result): a candidate must have a
mean OOF prediction within 25% of the training mean.  A model whose average prediction is far from the target's
average is paying pure bias no matter how well it ranks.  Declared before running.

CONFIGS: objective in {poisson, tweedie 1.1, tweedie 1.5} x link in {none, lincal}, cap 2500 throughout.
Everything else identical to 016/017/018: same pool (v2 + 1046 external), same folds, same skeleton leakage guard,
same weights, evaluated on v2's 320 rows.  CV 5-fold x 3 seeds, random / scaffold-grouped / source-grouped.
HEADLINE = source-grouped, SI=36067-excluded ratio.  Reference: 016 hurdle_aug 1.210 (LB 1,811,387), 017 best 1.711.

A-PRIORI GATE: beat 1.711 on the headline, pass the mean-prediction criterion, and have calibration ratio <= 1.5.
Run: .venv/bin/python experiments/019_poisson_linked/run.py | tee experiments/019_poisson_linked/stdout.txt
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
SEEDS = (42, 7, 2024); NFOLD = 5; CAP = 2500.0
GATE_BEAT, GATE_CALIB, GATE_MEAN_TOL = 1.711, 1.5, 0.25
W_V2, W_STRICT, W_RELAXED = 1.0, 1.0, 0.5
LGB_BASE = dict(n_estimators=400, learning_rate=0.05, num_leaves=15, min_child_samples=10,
                feature_fraction=0.3, bagging_fraction=0.8, bagging_freq=1, verbose=-1, n_jobs=8)
OBJ = {"poisson": dict(objective="poisson"),
       "tweedie11": dict(objective="tweedie", tweedie_variance_power=1.1),
       "tweedie15": dict(objective="tweedie", tweedie_variance_power=1.5)}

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
X, S, scaf = pickle.load(open(CACHE / f"feat_016_{hashlib.sha1('|'.join(pool.SMILES).encode()).hexdigest()[:16]}.pkl", "rb"))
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
def raw_pred(ti, vi, kw, sd):
    m = lgb.LGBMRegressor(random_state=sd, **LGB_BASE, **kw)
    return np.clip(m.fit(X[ti], y[ti], sample_weight=W[ti]).predict(X[vi]), 0.0, CAP)
def fit_link(v2_tr, kw, sd):
    """a + b*p fitted on INNER OOF of the v2 training rows against raw SI (zeros included)."""
    inner = np.zeros(len(v2_tr))
    for ia, ib in KFold(NFOLD, shuffle=True, random_state=sd).split(v2_tr):
        iv = v2_tr[ib]; inner[ib] = raw_pred(train_rows(v2_tr[ia], iv), iv, kw, sd)
    yr = y[v2_tr]; lo, hi = float(inner.min()), float(inner.max())
    A = np.c_[np.ones_like(inner), inner]; a0, b0 = np.linalg.lstsq(A, yr, rcond=None)[0]
    if b0 < 0: a0, b0 = float(yr.mean()), 0.0
    f = lambda v: np.clip(a0 + b0 * np.clip(v, lo, hi), 0.0, CAP)
    return f, float(np.mean((yr - f(inner)) ** 2)), (a0, b0)

NAMES = [f"{o}_{l}" for o in OBJ for l in ("none", "lincal")]
rows = []
for kind in ("random", "scaffold-grouped", "source-grouped"):
    P = {n: np.zeros(NV) for n in NAMES}; C = np.zeros(NV); EM = {n: 0.0 for n in NAMES if n.endswith("lincal")}
    ab = {}
    for sd in SEEDS:
        print(f"  [{kind}] seed {sd}", flush=True)
        for a, b in splits(kind, sd):
            v2_tr, va = np.asarray(a), np.asarray(b)
            C[va] += y[v2_tr].mean() / len(SEEDS)
            for o, kw in OBJ.items():
                pr = raw_pred(train_rows(v2_tr, va), va, kw, sd)
                P[f"{o}_none"][va] += pr / len(SEEDS)
                link, em, coef = fit_link(v2_tr, kw, sd)
                P[f"{o}_lincal"][va] += link(pr) / len(SEEDS)
                EM[f"{o}_lincal"] += em * len(va) / (NV * len(SEEDS)); ab[o] = coef
    out_i = int(np.argmax(y[:NV])); keep = np.arange(NV) != out_i
    b_ = float(np.mean((y[:NV] - C) ** 2)); bk = float(np.mean((y[:NV][keep] - C[keep]) ** 2))
    for n in NAMES:
        mse = float(np.mean((y[:NV] - P[n]) ** 2)); mk = float(np.mean((y[:NV][keep] - P[n][keep]) ** 2))
        rows.append(dict(cv=kind, model=n, mse=mse, ratio=b_ / mse, mse_no_outlier=mk, ratio_no_outlier=bk / mk,
                         calib_ratio=(mse / EM[n]) if n in EM else np.nan, mean_pred=float(P[n].mean()),
                         max_pred=float(P[n].max()), Epred2=float((P[n] ** 2).mean())))
    print("   links:", {o: (round(ab[o][0], 1), round(ab[o][1], 2)) for o in ab})
    pd.DataFrame(rows).to_csv(OUT / "cv_results.csv", index=False)
R = pd.DataFrame(rows)
print("\n=== raw-SI MSE on v2's 320 rows (cap %.0f; ratio = const/model) ===" % CAP)
print(R.round(3).to_string(index=False))
h = R[R.cv == "source-grouped"].set_index("model"); ymean = y[:NV].mean()
print(f"\nHEADLINE (source-grouped, outlier excluded)  [016 hurdle 1.210 -> LB 1,811,387 | 017 best 1.711]")
print(f"  train mean = {ymean:.1f}; mean-prediction criterion = within {GATE_MEAN_TOL:.0%} -> [{ymean*(1-GATE_MEAN_TOL):.0f}, {ymean*(1+GATE_MEAN_TOL):.0f}]")
for n in NAMES:
    mp = h.loc[n, "mean_pred"]; ok = abs(mp / ymean - 1) <= GATE_MEAN_TOL
    print(f"  {n:18s} {h.loc[n,'ratio_no_outlier']:.3f}x  mean pred {mp:7.1f} {'OK' if ok else 'FAILS mean criterion'}")
cands = [n for n in NAMES if abs(h.loc[n, "mean_pred"] / ymean - 1) <= GATE_MEAN_TOL]
if cands:
    best = max(cands, key=lambda n: h.loc[n, "ratio_no_outlier"]); bv = h.loc[best, "ratio_no_outlier"]
    cal = h.loc[best, "calib_ratio"]; cal = cal if np.isfinite(cal) else 1.0
    print(f"\nGATE: best candidate passing the mean criterion = '{best}' at {bv:.3f}x | need > {GATE_BEAT} | calibration {cal:.2f} (need <= {GATE_CALIB})")
    passed = bv > GATE_BEAT and cal <= GATE_CALIB
else:
    best, passed = None, False
    print("\nGATE: no candidate passes the mean-prediction criterion.")
if passed:
    print(f"GATE PASSED -> refitting '{best}' on the full pool and writing submission_019.csv")
    from rdkit.Chem import rdFingerprintGenerator, MACCSkeys, Descriptors
    from rdkit import DataStructs
    te = pd.read_csv(ROOT / "data/test.csv", usecols=["index", "SMILES"])
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    tmol = [Chem.MolFromSmiles(s) for s in te.SMILES]; ok = np.array([m is not None for m in tmol])
    Xt = np.zeros((len(te), X.shape[1]), dtype=np.float32)
    for i, m in enumerate(tmol):
        if m is None: continue
        f = gen.GetFingerprint(m)
        Xt[i] = np.concatenate([np.array(list(f), dtype=np.int8), np.array(list(MACCSkeys.GenMACCSKeys(m)), dtype=np.int8),
                np.nan_to_num(np.array([d(m) for _, d in Descriptors._descList], dtype=float), posinf=0, neginf=0).clip(-1e6, 1e6)])
    o = best.rsplit("_", 1)[0]; use_link = best.endswith("lincal"); kw = OBJ[o]
    preds = []
    for sd in SEEDS:
        m = lgb.LGBMRegressor(random_state=sd, **LGB_BASE, **kw).fit(X, y, sample_weight=W)
        pr = np.clip(m.predict(Xt), 0.0, CAP)
        if use_link:
            link, _, coef = fit_link(np.arange(NV), kw, sd); pr = link(pr); print("   test link a=%.1f b=%.2f" % coef)
        preds.append(pr)
    pred = np.where(ok, np.mean(preds, axis=0), ymean)
    print("  test predictions: mean %.1f median %.1f max %.1f  E[pred^2] %.0f  rows>1000 %d"
          % (pred.mean(), np.median(pred), pred.max(), (pred ** 2).mean(), int((pred > 1000).sum())))
    pd.DataFrame({"index": te["index"], "SI VACV": pred}).to_csv(OUT / "submission_019.csv", index=False)
else:
    print("GATE NOT PASSED -> no submission written (as declared a priori).")
