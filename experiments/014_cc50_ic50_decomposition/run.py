"""014 – Model log10 CC50 and log10 IC50 separately and recombine (log SI = logCC - logIC), instead of
modelling log SI directly.  Derives from 012 (log-signal ceiling) / 013 (log->raw link).

Motivation (measured on train, printed below):
  var log10 CC50 = 0.416, var log10 IC50 = 1.247, 2cov = 0.628 -> var log10 SI = 1.036.
  So SI variance is mostly IC50 (potency) variance, and SI is a RATIO of two noisy measurements, inheriting
  noise from both.  Modelling the two components separately may (a) denoise the target, (b) use the 81 train
  rows that have CC50 but no IC50 and are currently discarded, (c) let each half use the descriptors that
  actually drive it (cytotoxicity ~ lipophilicity/reactivity; potency ~ target-specific SAR).

RESTRICTED-COLUMN NOTE: CC50_uM / IC50_uM_VACV are used ONLY as TRAINING TARGETS on train.csv rows.
  They are never model inputs, so a prediction needs nothing but SMILES, and test.csv's copies of these two
  columns are never read by this script (reading them would reveal which test rows are placeholders - the 006
  trap).  If the team's restriction is absolute rather than "not as features", delete this experiment.

Models (declared before looking at results), all on the 012/013 feature matrix (ECFP2048+MACCS+RDKit desc):
  Tanimoto kNN (ECFP4, k=5, sim^3) and RandomForest, and AVG = their mean, for each of three targets:
    direct    : log10 SI       (239 rows with a real SI)
    logCC     : log10 CC50     (318 rows - includes the 81 placeholder rows)
    logIC     : log10 IC50     (239 rows)
  composite = logCC_hat - logIC_hat.
Stage B maps a log prediction to a raw conditional mean with 013's shrinking link `a + b*10**yhat`, fitted on
INNER out-of-fold predictions of the training fold only, with the same applicability-domain clipping.

CV: outer 5-fold x 3 seeds, random / scaffold-grouped(Murcko) / source-grouped(strain|Culture).  Folds are built
over ALL 320 train rows so the CC50-only rows are grouped honestly; metrics are computed on validation rows that
have the relevant target.  Source identity builds folds only, never a feature.

HEADLINE METRIC (per CLAUDE.md after 013): source-grouped, SI=36067-excluded raw-MSE ratio vs the in-fold constant.
A-PRIORI GATE for writing a submission: composite+link must reach >= 1.10x on that headline metric AND beat the
direct log-SI model there AND have a calibration ratio <= 1.5.  Otherwise no submission is written.

Run: .venv/bin/python experiments/014_cc50_ic50_decomposition/run.py | tee experiments/014_cc50_ic50_decomposition/stdout.txt
"""
import warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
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
RIDGE_ALPHA = 1.0; SHRINK_K = 2.0

# ---------------------------------------------------------------- 010 series policy (copied from 010, unchanged)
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
    return lambda d: 10 ** m.predict((mat(d).clip(lo, hi, axis=1) - mu) / sd) * np.mean(10 ** res)
def policy010(R, V):
    c0 = R[R.kind == "not_series"].SI.mean()
    if not np.isfinite(c0): c0 = R.SI.mean()
    out = np.full(len(V), float(c0))
    S_ = R[R.kind == "aroyl6"]; m1 = (V.kind == "aroyl6").values
    if len(S_) >= 8 and m1.any(): out[m1] = fit_ridge(S_)(V[m1])
    na = R[R.kind == "non_aroyl"].SI; m2 = (V.kind == "non_aroyl").values
    if m2.any() and len(na) > 0: out[m2] = (na.sum() + SHRINK_K * c0) / (len(na) + SHRINK_K)
    return np.clip(out, 0.5, float(R.SI.max()))

# ---------------------------------------------------------------- data (TARGETS only from the restricted columns)
tr = pd.read_csv(ROOT / "data/train.csv").rename(columns={"SI VACV": "SI"})
r = tr.SMILES.map(describe); tr["kind"] = [k for k, _ in r]; tr["feat"] = [f for _, f in r]
N = len(tr)
cc, ic = tr["CC50_uM"].values.astype(float), tr["IC50_uM_VACV"].values.astype(float)
has_cc = np.isfinite(cc) & (cc > 0); has_ic = np.isfinite(ic) & (ic > 0)
y_cc = np.where(has_cc, np.log10(np.where(has_cc, cc, 1)), np.nan)
y_ic = np.where(has_ic, np.log10(np.where(has_ic, ic, 1)), np.nan)
is_real = (tr.SI != 10000).values                                   # 239 rows with a real SI
y_si = np.where(is_real, np.log10(np.clip(tr.SI.values, 0.1, None)), np.nan)
raw_si = tr.SI.values.astype(float)
both = has_cc & has_ic
print(f"train rows {N}; CC50 {has_cc.sum()}, IC50 {has_ic.sum()}, both {both.sum()}, real SI {is_real.sum()}; "
      f"CC50-only (placeholder) rows usable by the CC model: {(has_cc & ~has_ic).sum()}")
print("variance decomposition on the %d rows with both: var logCC %.3f | var logIC %.3f | 2cov %.3f | var logSI %.3f | corr %.3f"
      % (both.sum(), np.var(y_cc[both]), np.var(y_ic[both]), 2 * np.cov(y_cc[both], y_ic[both])[0, 1],
         np.var(y_si[both]), np.corrcoef(y_cc[both], y_ic[both])[0, 1]))

mols = [Chem.MolFromSmiles(s) for s in tr.SMILES]
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
fps = [gen.GetFingerprint(m) for m in mols]
S = np.array([DataStructs.BulkTanimotoSimilarity(f, fps) for f in fps])
featrow = lambda m, f: np.concatenate([np.array(list(f), dtype=np.int8), np.array(list(MACCSkeys.GenMACCSKeys(m)), dtype=np.int8),
                                       np.nan_to_num(np.array([d(m) for _, d in Descriptors._descList], dtype=float), posinf=0, neginf=0).clip(-1e6, 1e6)])
X = np.array([featrow(m, f) for m, f in zip(mols, fps)])
scaf = pd.factorize(pd.Series([MurckoScaffold.MurckoScaffoldSmiles(mol=m) for m in mols]))[0]
src = pd.factorize(tr.strain.str.lower().str.strip() + "|" + tr.Culture.str.lower().str.strip())[0]
rng = lambda sd: np.random.RandomState(sd)
def splits(kind, sd):
    if kind == "random": return KFold(NFOLD, shuffle=True, random_state=sd).split(np.arange(N))
    g = scaf if kind == "scaffold-grouped" else src
    perm = rng(sd).permutation(g.max() + 1)
    return GroupKFold(NFOLD).split(np.arange(N), groups=perm[g])

def fit_target(ti, vi, mask, y, sd):
    """kNN + RF + AVG for target y, trained on the rows of ti where mask holds; predicts all of vi."""
    t = ti[mask[ti]]
    if len(t) < 10: return {m: np.full(len(vi), np.nanmean(y[t]) if len(t) else 0.0) for m in ("kNN", "RF", "AVG")}
    knn = []
    for i in vi:
        s = S[i, t]; j = np.argsort(-s)[:K_NN]; w = s[j] ** 3 + 1e-6
        knn.append(float((w * y[t][j]).sum() / w.sum()))
    o = {"kNN": np.array(knn)}
    o["RF"] = RandomForestRegressor(300, min_samples_leaf=2, max_features=0.3, random_state=sd, n_jobs=4).fit(X[t], y[t]).predict(X[vi])
    o["AVG"] = (o["kNN"] + o["RF"]) / 2
    return o
def log_preds(ti, vi, sd):
    """-> dict name -> predicted log10 SI for rows vi"""
    d = fit_target(ti, vi, is_real, y_si, sd); c = fit_target(ti, vi, has_cc, y_cc, sd); i_ = fit_target(ti, vi, has_ic, y_ic, sd)
    out = {f"direct-{m}": d[m] for m in d}
    out.update({f"composite-{m}": c[m] - i_[m] for m in c})
    return out, c, i_
LOGM = [f"{a}-{m}" for a in ("direct", "composite") for m in ("kNN", "RF", "AVG")]

def fit_links(ti, sd):
    """013's shrinking link a + b*10**yhat, estimated on INNER OOF of the training fold (real-SI rows only)."""
    tr_real = ti[is_real[ti]]
    inner = {m: np.full(len(tr_real), np.nan) for m in LOGM}
    pos = {int(v): k for k, v in enumerate(tr_real)}
    for a, b in KFold(NFOLD, shuffle=True, random_state=sd).split(ti):
        p, _, _ = log_preds(ti[a], ti[b], sd)
        for j, row in enumerate(ti[b]):
            if row in pos:
                for m in LOGM: inner[m][pos[row]] = p[m][j]
    yr = raw_si[tr_real]; cap = float(yr.max()); links, exp_mse = {}, {}
    for m in LOGM:
        yh = inner[m]; ok = np.isfinite(yh)
        z = 10 ** yh[ok]; lo, hi = float(z.min()), float(z.max())
        A = np.c_[np.ones_like(z), z]; a0, b0 = np.linalg.lstsq(A, yr[ok], rcond=None)[0]
        if b0 < 0: a0, b0 = float(yr[ok].mean()), 0.0
        f = lambda v, lo=lo, hi=hi, a0=a0, b0=b0, cap=cap: np.clip(a0 + b0 * np.clip(10 ** v, lo, hi), 0.5, cap)
        links[m] = f; exp_mse[m] = float(np.mean((yr[ok] - f(yh[ok])) ** 2))
    return links, exp_mse

# ---------------------------------------------------------------- CV
CANDS = ["const", "010"] + LOGM + ["blend_010_compositeAVG"]
log_rows, raw_rows = [], []
for kind in ("random", "scaffold-grouped", "source-grouped"):
    LP = {m: np.zeros(N) for m in LOGM}; CP = {m: np.zeros(N) for m in ("kNN", "RF", "AVG")}; IP = {m: np.zeros(N) for m in ("kNN", "RF", "AVG")}
    RP = {c: np.zeros(N) for c in CANDS}; BM_si = np.zeros(N); BM_cc = np.zeros(N); BM_ic = np.zeros(N)
    EM = {m: 0.0 for m in LOGM}
    for sd in SEEDS:
        print(f"  [{kind}] seed {sd}", flush=True)
        for ti, vi in splits(kind, sd):
            links, exp_mse = fit_links(ti, sd)
            p, c, i_ = log_preds(ti, vi, sd)
            for m in LOGM: LP[m][vi] += p[m] / len(SEEDS)
            for m in CP: CP[m][vi] += c[m] / len(SEEDS); IP[m][vi] += i_[m] / len(SEEDS)
            BM_si[vi] += np.nanmean(y_si[ti[is_real[ti]]]) / len(SEEDS)
            BM_cc[vi] += np.nanmean(y_cc[ti[has_cc[ti]]]) / len(SEEDS)
            BM_ic[vi] += np.nanmean(y_ic[ti[has_ic[ti]]]) / len(SEEDS)
            RP["const"][vi] += raw_si[ti[is_real[ti]]].mean() / len(SEEDS)
            RP["010"][vi] += policy010(tr.iloc[ti[is_real[ti]]], tr.iloc[vi]) / len(SEEDS)
            for m in LOGM: RP[m][vi] += links[m](p[m]) / len(SEEDS)
            nv = is_real[vi].sum()
            for m in LOGM: EM[m] += exp_mse[m] * nv / (is_real.sum() * len(SEEDS))
    RP["blend_010_compositeAVG"] = 0.5 * RP["010"] + 0.5 * RP["composite-AVG"]
    # ---- log-scale report
    r2 = lambda y, p, b, m: 1 - np.sum((y[m] - p[m]) ** 2) / np.sum((y[m] - b[m]) ** 2)
    for nm, y_, P_, B_, msk in [("log10 CC50", y_cc, CP, BM_cc, has_cc), ("log10 IC50", y_ic, IP, BM_ic, has_ic)]:
        for m in ("kNN", "RF", "AVG"):
            log_rows.append(dict(cv=kind, target=nm, model=m, n=int(msk.sum()),
                                 spearman=spearmanr(P_[m][msk], y_[msk])[0], R2=r2(y_, P_[m], B_, msk)))
    for m in LOGM:
        log_rows.append(dict(cv=kind, target="log10 SI", model=m, n=int(is_real.sum()),
                             spearman=spearmanr(LP[m][is_real], y_si[is_real])[0], R2=r2(y_si, LP[m], BM_si, is_real)))
    # ---- raw-scale report (real-SI rows; headline = source-grouped, outlier excluded)
    ridx = np.where(is_real)[0]; out_i = ridx[np.argmax(raw_si[ridx])]
    keep = ridx[ridx != out_i]
    base = float(np.mean((raw_si[ridx] - RP["const"][ridx]) ** 2)); base_k = float(np.mean((raw_si[keep] - RP["const"][keep]) ** 2))
    for c in CANDS:
        mse = float(np.mean((raw_si[ridx] - RP[c][ridx]) ** 2)); mse_k = float(np.mean((raw_si[keep] - RP[c][keep]) ** 2))
        raw_rows.append(dict(cv=kind, model=c, mse=mse, ratio=base / mse, mse_no_outlier=mse_k, ratio_no_outlier=base_k / mse_k,
                             calib_ratio=(mse / EM[c]) if c in EM else np.nan, mean_pred=float(RP[c][ridx].mean()), max_pred=float(RP[c][ridx].max())))
    pd.DataFrame(log_rows).to_csv(OUT / "cv_results_log.csv", index=False)
    pd.DataFrame(raw_rows).to_csv(OUT / "cv_results_raw.csv", index=False)
L, R = pd.DataFrame(log_rows), pd.DataFrame(raw_rows)
print("\n=== Stage A: log-scale skill (R2 vs the in-fold mean of that target) ===")
print(L.round(3).to_string(index=False))
print("\n=== Stage B: raw-SI MSE on the 239 real-SI rows (ratio = const/model; >1 better) ===")
print(R.round(3).to_string(index=False))
h = R[R.cv == "source-grouped"].set_index("model").ratio_no_outlier
print("\nHEADLINE (source-grouped, SI=36067 excluded): " + " | ".join(f"{k} {h[k]:.3f}x" for k in ("010", "direct-AVG", "composite-AVG", "blend_010_compositeAVG")))

best = "composite-AVG"
cal = R[(R.model == best) & (R.cv == "source-grouped")].calib_ratio.iloc[0]
print(f"\nGATE for '{best}': headline {h[best]:.3f}x (need >= {GATE_RATIO} and > direct-AVG {h['direct-AVG']:.3f}x), calibration {cal:.2f} (need <= {GATE_CALIB})")
if h[best] >= GATE_RATIO and h[best] > h["direct-AVG"] and cal <= GATE_CALIB:
    print("GATE PASSED -> fitting on all train rows and writing submission_014.csv")
    te = pd.read_csv(ROOT / "data/test.csv", usecols=["index", "SMILES", "strain", "Culture"])   # restricted columns never read
    rt = te.SMILES.map(describe); te["kind"] = [k for k, _ in rt]; te["feat"] = [f for _, f in rt]
    tem = [Chem.MolFromSmiles(s) for s in te.SMILES]; tefp = [gen.GetFingerprint(m) for m in tem]
    Xt = np.array([featrow(m, f) for m, f in zip(tem, tefp)]); St = np.array([DataStructs.BulkTanimotoSimilarity(f, fps) for f in tefp])
    def pred_target(mask, y, sd):
        t = np.where(mask)[0]
        knn = [float(((St[i, t][np.argsort(-St[i, t])[:K_NN]] ** 3 + 1e-6) * y[t][np.argsort(-St[i, t])[:K_NN]]).sum()
                     / (St[i, t][np.argsort(-St[i, t])[:K_NN]] ** 3 + 1e-6).sum()) for i in range(len(te))]
        rf = RandomForestRegressor(300, min_samples_leaf=2, max_features=0.3, random_state=sd, n_jobs=4).fit(X[t], y[t]).predict(Xt)
        return (np.array(knn) + rf) / 2
    pc = np.mean([pred_target(has_cc, y_cc, sd) for sd in SEEDS], axis=0)
    pi = np.mean([pred_target(has_ic, y_ic, sd) for sd in SEEDS], axis=0)
    links, _ = fit_links(np.arange(N), SEEDS[0])
    p_log = links[best](pc - pi); p010 = policy010(tr[is_real], te)
    pred = 0.5 * p010 + 0.5 * p_log
    print("test predictions: mean %.1f median %.1f min %.1f max %.1f" % (pred.mean(), np.median(pred), pred.min(), pred.max()))
    pd.DataFrame({"index": te["index"], "SI VACV": pred}).to_csv(OUT / "submission_014.csv", index=False)
    d = te[["index", "kind"]].copy(); d["logCC_hat"] = pc; d["logIC_hat"] = pi; d["p_log"] = p_log; d["p_010"] = p010; d["pred"] = pred
    d.to_csv(OUT / "test_predictions_detail.csv", index=False)
else:
    print("GATE NOT PASSED -> no submission written (as declared a priori).")
