"""013 – Turn the log-scale structure signal (012) into a raw-scale conditional mean, and ask whether it
adds anything on top of the 010 series QSAR.  Derives from 010 (series QSAR) + 012 (log-signal ceiling).

Why a two-stage model: 012 showed Spearman ~0.68 / R^2 ~0.44 on log10(SI) under scaffold-grouped CV, but we are
scored on raw-SI MSE, where E[SI|x] is the optimal prediction, not 10**E[log SI|x].  So stage 2 maps the
log-scale prediction to a raw-scale expectation, and its parameters are estimated from INNER out-of-fold
log-predictions of the training fold only (never from the outer validation rows, never from the LB).

Models (all declared before looking at any result):
  base (log10 SI) : Tanimoto kNN (ECFP4, k=5, sim^3 weights), RandomForest(ECFP2048+MACCS+RDKit descriptors),
                    AVG = mean of the two (the a-priori "final" base, mirroring 001/003).
  link (raw SI)   : 'smear'  pred = 10**yhat * mean(10**inner_residual)          (Duan smearing)
                    'lincal' pred = a + b * 10**yhat, (a,b) = least squares on inner OOF, b forced >= 0
                             (this is smearing + shrinkage in one step: b < 1 shrinks automatically)
                    both with 10**yhat clipped to the inner-OOF range (applicability domain) and the final
                    prediction clipped to [0.5, max train SI of the fold].
  comparators     : in-fold constant mean; the 010 policy refit in-fold; a-priori 50/50 blend of 010 and lincal-AVG.

CV: outer 5-fold x 3 seeds under random / scaffold-grouped(Murcko) / source-grouped(strain|Culture) schemes.
    Source identity is used ONLY to build folds, never as a feature.
Metrics: raw-SI MSE over the 239 real-SI train rows, ratio vs the in-fold constant, and the same without the
    single SI=36067 row.  Plus the calibration ratio realised-OOF-MSE / expected-MSE (from the model's own
    inner-OOF fit); >~1.5 means overconfident.

A-PRIORI DECISION RULE (stated before running): write a test submission only if the chosen candidate reaches
    >= 1.10x the constant under BOTH scaffold-grouped and source-grouped CV AND has a calibration ratio <= 1.5
    under source-grouped CV.  Otherwise print "gate not passed" and write no submission.

Inputs: SMILES + train SI only.  No Title/names, no provenance strings as features, no CC50/IC50 columns,
no test labels, no leaderboard-derived numbers.  SI == 10000 rows (IC50 missing) are excluded from fitting.
Run: .venv/bin/python experiments/013_log_to_raw_expectation/run.py | tee experiments/013_log_to_raw_expectation/stdout.txt
"""
import warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import KFold, GroupKFold
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator, MACCSkeys, Descriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[2]; OUT = Path(__file__).resolve().parent
SEEDS = (42, 7, 2024); NFOLD = 5; K_NN = 5
GATE_RATIO, GATE_CALIB = 1.10, 1.5
BLEND_W = 0.5                                    # a-priori weight of the 010 series QSAR in the blend
RIDGE_ALPHA = 1.0; SHRINK_K = 2.0                # 010's constants, unchanged

# ---------------------------------------------------------------- 010 series description (copied from 010, unchanged)
CORE = Chem.MolFromSmarts("[NX3]1C(=O)[CH]2[CH]3[#6]~[#6][CH]([CH]4C[CH]34)[CH]2C1=O")
AROYL = Chem.MolFromSmarts("[a;r5,r6]-[CX3](=O)[NX3H][NX3]([CX3]=O)[CX3]=O")
SUBST = {"F": (.14, .34, .06), "Cl": (.71, .37, .23), "Br": (.86, .39, .23), "I": (1.12, .35, .18), "CF3": (.88, .43, .54),
         "NO2": (-.28, .71, .78), "CH3": (.56, -.07, -.17), "OCH3": (-.02, .12, -.27), "NH2": (-1.23, -.16, -.66),
         "NMe2": (.18, -.16, -.83), "OH": (-.67, .12, -.37)}
def subst_key(m, atom):
    s = atom.GetSymbol(); nbrs = [n for n in atom.GetNeighbors()]
    if s in ("F", "Cl", "Br", "I"): return s
    if s == "N":
        if sum(1 for n in nbrs if n.GetSymbol() == "O") == 2: return "NO2"
        h = [n for n in nbrs if n.GetSymbol() == "C" and not n.GetIsAromatic()]
        return "NMe2" if len(h) == 2 else "NH2"
    if s == "O":
        c = [n for n in nbrs if not n.GetIsAromatic()]
        if not c: return "OH"
        chain = 1; cur = c[0]; seen = {atom.GetIdx()}
        while True:
            nxt = [n for n in cur.GetNeighbors() if n.GetSymbol() == "C" and n.GetIdx() not in seen and not n.GetIsAromatic()]
            seen.add(cur.GetIdx())
            if not nxt: break
            chain += 1; cur = nxt[0]
        return ("OR", chain)
    if s == "C":
        if sum(1 for n in nbrs if n.GetSymbol() == "F") == 3: return "CF3"
        if all(n.GetSymbol() in ("H",) or n.GetIdx() == atom.GetIdx() for n in nbrs if not n.GetIsAromatic() and n.GetIdx() not in [x.GetIdx() for x in atom.GetNeighbors() if x.IsInRing()]) and len(nbrs) == 1: return "CH3"
    return None
def describe(smi):
    m = Chem.MolFromSmiles(smi)
    if not m.HasSubstructMatch(CORE): return "not_series", None
    hit = m.GetSubstructMatch(AROYL)
    if not hit: return "non_aroyl", None
    a0 = hit[0]; ring = min((r for r in m.GetRingInfo().AtomRings() if a0 in r), key=len)
    if len(ring) == 5: return "aroyl5", None
    pos = {i: min(abs(ring.index(i) - ring.index(a0)), len(ring) - abs(ring.index(i) - ring.index(a0))) for i in ring}
    pi = sig = 0.0; n_ortho = ring_n = 0
    for i in ring:
        at = m.GetAtomWithIdx(i)
        if at.GetSymbol() == "N":
            ring_n = 1; n_ortho += int(pos[i] == 1); continue
        for nb in at.GetNeighbors():
            if nb.GetIdx() in ring or nb.GetIdx() == hit[1]: continue
            k = subst_key(m, nb)
            if k is None: continue
            if isinstance(k, tuple): p, sm, sp = (-.02 + .5 * (k[1] - 1), .12, -.27)
            else: p, sm, sp = SUBST[k]
            d = pos[i]; pi += p; sig += sm if d == 2 else sp; n_ortho += int(d == 1)
    return "aroyl6", dict(pi_sum=pi, sigma_sum=sig, n_ortho=n_ortho, ring_N=ring_n)
FE = ["pi_sum", "sigma_sum", "n_ortho", "ring_N"]
mat = lambda d: pd.DataFrame(list(d.feat), index=d.index)[FE]
def fit_ridge(df):
    Xr = mat(df); mu, sd = Xr.mean(), Xr.std().replace(0, 1); lo, hi = Xr.min(), Xr.max()
    lg = np.log10(df.SI.clip(lower=0.5))
    m = Ridge(alpha=RIDGE_ALPHA).fit((Xr - mu) / sd, lg); res = lg - m.predict((Xr - mu) / sd)
    smear = np.mean(10 ** res)
    return lambda d: 10 ** m.predict((mat(d).clip(lo, hi, axis=1) - mu) / sd) * smear
def policy010(R, V):
    """the 010 prediction policy, refit on the training rows R, applied to V (both real-SI frames)."""
    c0 = R[R.kind == "not_series"].SI.mean()
    if not np.isfinite(c0): c0 = R.SI.mean()
    out = np.full(len(V), float(c0))
    S_ = R[R.kind == "aroyl6"]; m1 = (V.kind == "aroyl6").values
    if len(S_) >= 8 and m1.any(): out[m1] = fit_ridge(S_)(V[m1])
    na = R[R.kind == "non_aroyl"].SI; m2 = (V.kind == "non_aroyl").values
    if m2.any() and len(na) > 0: out[m2] = (na.sum() + SHRINK_K * c0) / (len(na) + SHRINK_K)
    return np.clip(out, 0.5, float(R.SI.max()))

# ---------------------------------------------------------------- data + features
tr = pd.read_csv(ROOT / "data/train.csv").rename(columns={"SI VACV": "SI"})
r = tr.SMILES.map(describe); tr["kind"] = [k for k, _ in r]; tr["feat"] = [f for _, f in r]
real = tr[tr.SI != 10000].reset_index(drop=True)                 # 239 real measurements (keeps the SI=36067 row)
yraw = real.SI.values.astype(float); ylog = np.log10(real.SI.clip(lower=0.1).values); n = len(real)
mols = [Chem.MolFromSmiles(s) for s in real.SMILES]
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
fps = [gen.GetFingerprint(m) for m in mols]
S = np.array([DataStructs.BulkTanimotoSimilarity(f, fps) for f in fps])
featrow = lambda m, f: np.concatenate([np.array(list(f), dtype=np.int8), np.array(list(MACCSkeys.GenMACCSKeys(m)), dtype=np.int8),
                                       np.nan_to_num(np.array([d(m) for _, d in Descriptors._descList], dtype=float), posinf=0, neginf=0).clip(-1e6, 1e6)])
X = np.array([featrow(m, f) for m, f in zip(mols, fps)])
scaf = pd.factorize(pd.Series([MurckoScaffold.MurckoScaffoldSmiles(mol=m) for m in mols]))[0]
src = pd.factorize(real.strain.str.lower().str.strip() + "|" + real.Culture.str.lower().str.strip())[0]
OUTLIER = int(np.argmax(yraw))
print(f"n={n} real-SI train molecules; SI mean {yraw.mean():.1f} median {np.median(yraw):.1f} max {yraw.max():.0f}; "
      f"log10 SI mean {ylog.mean():.2f} std {ylog.std():.2f}; scaffolds {scaf.max()+1}, sources {src.max()+1}")
print("kinds:", dict(real.kind.value_counts()))

MODELS = ("kNN", "RF", "AVG")
rng = lambda sd: np.random.RandomState(sd)
def splits(kind, sd, idx):
    k = len(idx)
    if kind == "random": return KFold(NFOLD, shuffle=True, random_state=sd).split(idx)
    g = scaf[idx] if kind == "scaffold-grouped" else src[idx]
    gg = pd.factorize(pd.Series(g))[0]; perm = rng(sd).permutation(gg.max() + 1)
    return GroupKFold(min(NFOLD, gg.max() + 1)).split(idx, groups=perm[gg])
def log_preds(ti, vi, sd):
    out = {}
    knn = []
    for i in vi:
        s = S[i, ti]; j = np.argsort(-s)[:K_NN]; w = s[j] ** 3 + 1e-6
        knn.append(float((w * ylog[ti][j]).sum() / w.sum()))
    out["kNN"] = np.array(knn)
    out["RF"] = RandomForestRegressor(300, min_samples_leaf=2, max_features=0.3, random_state=sd, n_jobs=4).fit(X[ti], ylog[ti]).predict(X[vi])
    out["AVG"] = (out["kNN"] + out["RF"]) / 2
    return out
def fit_links(ti, sd):
    """estimate the log->raw link on INNER out-of-fold predictions of the training rows ti."""
    inner = {m: np.zeros(len(ti)) for m in MODELS}
    for a, b in KFold(NFOLD, shuffle=True, random_state=sd).split(ti):
        p = log_preds(ti[a], ti[b], sd)
        for m in MODELS: inner[m][b] = p[m]
    cap = float(yraw[ti].max()); yr = yraw[ti]
    links, exp_mse = {}, {}
    for m in MODELS:
        z = 10 ** inner[m]; lo, hi = float(z.min()), float(z.max())
        smear = float(np.mean(10 ** (ylog[ti] - inner[m])))
        A = np.c_[np.ones_like(z), z]; a0, b0 = np.linalg.lstsq(A, yr, rcond=None)[0]
        if b0 < 0: a0, b0 = float(yr.mean()), 0.0
        f_sm = lambda yh, lo=lo, hi=hi, smear=smear, cap=cap: np.clip(np.clip(10 ** yh, lo, hi) * smear, 0.5, cap)
        f_lc = lambda yh, lo=lo, hi=hi, a0=a0, b0=b0, cap=cap: np.clip(a0 + b0 * np.clip(10 ** yh, lo, hi), 0.5, cap)
        links[f"{m}-smear"] = f_sm; links[f"{m}-lincal"] = f_lc
        exp_mse[f"{m}-smear"] = float(np.mean((yr - f_sm(inner[m])) ** 2))
        exp_mse[f"{m}-lincal"] = float(np.mean((yr - f_lc(inner[m])) ** 2))
        if m == "AVG": print(f"    link AVG: smear x{smear:.2f} | lincal a={a0:.1f} b={b0:.2f} | inner z range {lo:.0f}..{hi:.0f}")
    return links, exp_mse

CANDS = ["const", "010"] + [f"{m}-{l}" for m in MODELS for l in ("smear", "lincal")] + ["blend_010_AVGlincal"]
rows = []
for kind in ("random", "scaffold-grouped", "source-grouped"):
    P = {c: np.zeros(n) for c in CANDS}; EM = {c: 0.0 for c in CANDS if c not in ("const", "010", "blend_010_AVGlincal")}
    for sd in SEEDS:
        print(f"  [{kind}] seed {sd}")
        for ti, vi in splits(kind, sd, np.arange(n)):
            links, exp_mse = fit_links(ti, sd)
            lp = log_preds(ti, vi, sd)
            P["const"][vi] += yraw[ti].mean() / len(SEEDS)
            P["010"][vi] += policy010(real.iloc[ti], real.iloc[vi]) / len(SEEDS)
            for name, f in links.items(): P[name][vi] += f(lp[name.split("-")[0]]) / len(SEEDS)
            for name in EM: EM[name] += exp_mse[name] * len(vi) / (n * len(SEEDS))
    P["blend_010_AVGlincal"] = BLEND_W * P["010"] + (1 - BLEND_W) * P["AVG-lincal"]
    keep = np.arange(n) != OUTLIER
    base = float(np.mean((yraw - P["const"]) ** 2)); base_k = float(np.mean((yraw[keep] - P["const"][keep]) ** 2))
    for c in CANDS:
        mse = float(np.mean((yraw - P[c]) ** 2)); mse_k = float(np.mean((yraw[keep] - P[c][keep]) ** 2))
        rows.append(dict(cv=kind, model=c, mse=mse, ratio=base / mse, mse_no_outlier=mse_k, ratio_no_outlier=base_k / mse_k,
                         exp_mse=EM.get(c, np.nan), calib_ratio=(mse / EM[c]) if c in EM else np.nan,
                         mean_pred=float(P[c].mean()), max_pred=float(P[c].max())))
    pd.DataFrame(rows).to_csv(OUT / "cv_results.csv", index=False)
res = pd.DataFrame(rows)
print("\n=== OOF raw-SI MSE over the 239 real-SI rows (ratio = const MSE / model MSE; >1 is better) ===")
print(res.round(3).to_string(index=False))

# ---------------------------------------------------------------- a-priori gate
best = "blend_010_AVGlincal"
g = res[res.model == best].set_index("cv")
r_sc, r_so = g.loc["scaffold-grouped", "ratio"], g.loc["source-grouped", "ratio"]
cal = res[(res.model == "AVG-lincal") & (res.cv == "source-grouped")].calib_ratio.iloc[0]
print(f"\nGATE for '{best}': scaffold-grouped {r_sc:.3f}x (need >= {GATE_RATIO}), source-grouped {r_so:.3f}x "
      f"(need >= {GATE_RATIO}), calibration ratio of its log part {cal:.2f} (need <= {GATE_CALIB})")
if r_sc >= GATE_RATIO and r_so >= GATE_RATIO and cal <= GATE_CALIB:
    print("GATE PASSED -> fitting on all 239 real-SI rows and writing submission_013.csv")
    te = pd.read_csv(ROOT / "data/test.csv")
    rt = te.SMILES.map(describe); te["kind"] = [k for k, _ in rt]; te["feat"] = [f for _, f in rt]
    tem = [Chem.MolFromSmiles(s) for s in te.SMILES]; tefp = [gen.GetFingerprint(m) for m in tem]
    Xt = np.array([featrow(m, f) for m, f in zip(tem, tefp)])
    St = np.array([DataStructs.BulkTanimotoSimilarity(f, fps) for f in tefp])
    allidx = np.arange(n)
    pl = {m: np.zeros(len(te)) for m in MODELS}
    for sd in SEEDS:
        knn = []
        for i in range(len(te)):
            s = St[i]; j = np.argsort(-s)[:K_NN]; w = s[j] ** 3 + 1e-6; knn.append(float((w * ylog[j]).sum() / w.sum()))
        pl["kNN"] += np.array(knn) / len(SEEDS)
        pl["RF"] += RandomForestRegressor(300, min_samples_leaf=2, max_features=0.3, random_state=sd, n_jobs=4).fit(X, ylog).predict(Xt) / len(SEEDS)
    pl["AVG"] = (pl["kNN"] + pl["RF"]) / 2
    links, _ = fit_links(allidx, SEEDS[0])
    p_log = links["AVG-lincal"](pl["AVG"]); p_010 = policy010(real, te)
    pred = BLEND_W * p_010 + (1 - BLEND_W) * p_log
    print(f"test predictions: mean {pred.mean():.1f}, median {np.median(pred):.1f}, min {pred.min():.1f}, max {pred.max():.1f}")
    pd.DataFrame({"index": te["index"], "SI VACV": pred}).to_csv(OUT / "submission_013.csv", index=False)
    d = te[["index", "kind"]].copy(); d["p_010"] = p_010; d["p_log"] = p_log; d["pred"] = pred
    d["log10_SI_hat"] = pl["AVG"]; d.to_csv(OUT / "test_predictions_detail.csv", index=False)
else:
    print("GATE NOT PASSED -> no submission written (as declared a priori).")
