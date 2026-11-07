"""016 – Rebuild on the corrected v2 labels + the external dataset, aimed only at tail magnitude.
Derives from 010 (series QSAR), 013 (log->raw link), 014 (decomposition), 015 (dataset audit).

WHY THIS SHAPE.  v2 fixed the labels (SI = 0 whenever CC50 or IC50 is missing; v1's 10000 was a bug).  Under v2 the
83 zero rows carry 0.3% of the squared error against the best constant and the single SI=36067 row carries 94.4%, so
a perfect inactive-classifier is worth 1.004x.  The ONLY thing that moves this metric is the magnitude of the high-SI
tail.  015's dataset supplies 956 new molecules, 27 of them above SI 1000 (we had 7), concentrated in nucleoside
phosphonates (14) and the tecovirimat core (8).  So: keep 010's interpretable series QSAR, refit it on the enlarged
series, and add a hurdle model that predicts E[SI] = P(active) * E[SI | active] with 013's shrinking link.

MODEL (hurdle / two-part, the standard form for zero-inflated heavy-tailed data, and interpretable as chemistry:
"is it active at all?" x "if active, how selective?"):
    p_act  = RandomForestClassifier on ECFP2048+MACCS+RDKit desc,  target 1[SI > 0]
    yhat   = mean(Tanimoto-kNN, RandomForest) on log10(SI) over ACTIVE rows only
    link   = a + b * (p_act * clip(10**yhat, AD)) fitted by least squares on INNER out-of-fold predictions of the
             training fold against raw SI INCLUDING the zeros, b forced >= 0 (smearing + shrinkage in one step)
    cap    = max SI among the v2 training-fold rows.  Declared a priori: we predict organizer-provenance molecules,
             so the applicability domain is the organizers' own range, NOT the external max (157026 vs 36067).

TRAINING POOL per fold (external rows are extra TRAINING data only; we are always evaluated on v2 rows):
    classifier : v2 training-fold rows + external `strict`/`relaxed_cell_line` actives (label 1) + external
                 `inactive` rows (label 0 - genuine censored inactives per 015, ic50_censored = 1 on all 556)
    regression : v2 training-fold ACTIVE rows + external `strict`/`relaxed_cell_line` actives
    sample weights declared a priori: v2 = 1.0, external strict = 1.0, external relaxed_cell_line = 0.5
    LEAKAGE GUARD: any external row whose InChIKey SKELETON (first block) appears in the validation fold is dropped
    from that fold's training pool.  015 found 74 skeleton-level overlaps with test, so stereo/salt variants of a
    held-out molecule must not be trainable on.  External rows are also collapsed by median per
    (inchikey, doi, cell_line) first (015: 23 duplicate rows).

EVALUATION: v2's 320 rows.  CV outer 5-fold x 3 seeds, random / scaffold-grouped (Murcko) / source-grouped
(strain|Culture).  HEADLINE METRIC (CLAUDE.md after 013): source-grouped, SI=36067-excluded raw-MSE ratio.

A-PRIORI GATE (declared here before running): write a submission only if the best augmented candidate
  (a) reaches >= 1.10x the constant on the headline metric,
  (b) beats `qsar010_v2` (the current LB champion, refit in-fold) by >= 10% relative on the headline, and
  (c) has a calibration ratio <= 1.5 on the headline scheme.
Otherwise print "gate not passed" and write nothing.

INPUTS: SMILES only as model input.  v2 `SI VACV` and the external `si` as training targets.  strain/Culture only
to build source folds.  Never reads test.csv's CC50_uM / IC50_uM_VACV (usecols is explicit).  No Titles, no
provenance strings as features, no LB-derived numbers, no test labels.
Run: .venv/bin/python experiments/016_v2_augmented_hurdle/run.py | tee experiments/016_v2_augmented_hurdle/stdout.txt
"""
import warnings, pickle, hashlib; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import KFold, GroupKFold
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import Ridge
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator, MACCSkeys, Descriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Chem.inchi import MolToInchiKey
RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[2]; OUT = Path(__file__).resolve().parent
CACHE = ROOT / ".cache"; CACHE.mkdir(exist_ok=True)
SEEDS = (42, 7, 2024); NFOLD = 5; K_NN = 5
GATE_RATIO, GATE_REL, GATE_CALIB = 1.10, 1.10, 1.5
W_V2, W_STRICT, W_RELAXED = 1.0, 1.0, 0.5
RIDGE_ALPHA = 1.0; SHRINK_K = 2.0

# ------------------------------------------------------------------ 010 series description (copied from 010)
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
    if m is None: return "unparsed", None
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
def policy010(R, V, cap):
    """010's policy fitted on frame R (needs columns SI, kind, feat), applied to V."""
    Ra = R[R.SI > 0]
    c0 = Ra[Ra.kind == "not_series"].SI.mean()
    if not np.isfinite(c0): c0 = Ra.SI.mean() if len(Ra) else 0.0
    out = np.full(len(V), float(c0))
    S_ = Ra[Ra.kind == "aroyl6"]; m1 = (V.kind == "aroyl6").values
    if len(S_) >= 8 and m1.any(): out[m1] = fit_ridge(S_)(V[m1])
    na = Ra[Ra.kind == "non_aroyl"].SI; m2 = (V.kind == "non_aroyl").values
    if m2.any() and len(na) > 0: out[m2] = (na.sum() + SHRINK_K * c0) / (len(na) + SHRINK_K)
    return np.clip(out, 0.0, cap)

# ------------------------------------------------------------------ data
v2 = pd.read_csv(ROOT / "data/train_v2.csv").rename(columns={"SI VACV": "SI"})
ext = pd.read_csv(ROOT / "data/vacv-si-dataset/vacv_si_train_ready.csv")
ext = ext[ext.pairing.isin(["strict", "relaxed_cell_line", "inactive"])].copy()
ext = ext.groupby(["inchikey", "doi", "cell_line", "pairing"], dropna=False, as_index=False).agg(
    smiles=("smiles", "first"), si=("si", "median"))                                   # 015: collapse the 23 dup rows
def ikey(s):
    m = Chem.MolFromSmiles(s); return MolToInchiKey(m) if m else None
v2["ik"] = v2.SMILES.map(ikey)
v2["skel"] = v2.ik.map(lambda k: k.split("-")[0] if isinstance(k, str) else None)
ext["skel"] = ext.inchikey.map(lambda k: k.split("-")[0] if isinstance(k, str) else None)
v2_keys = set(v2.ik.dropna())
ext = ext[~ext.inchikey.isin(v2_keys)].reset_index(drop=True)                            # keep v2's own labels authoritative
ext["w"] = np.where(ext.pairing == "relaxed_cell_line", W_RELAXED, W_STRICT)
v2["w"] = W_V2
for d, col in ((v2, "SMILES"), (ext, "smiles")):
    r = d[col].map(describe); d["kind"] = [k for k, _ in r]; d["feat"] = [f for _, f in r]
ext = ext.rename(columns={"smiles": "SMILES", "si": "SI"})
pool = pd.concat([v2[["SMILES", "SI", "skel", "w", "kind", "feat"]].assign(src="v2"),
                  ext[["SMILES", "SI", "skel", "w", "kind", "feat"]].assign(src="ext")], ignore_index=True)
NV = len(v2); NP = len(pool)
print(f"v2 rows {NV} (zeros {(v2.SI==0).sum()}, actives {(v2.SI>0).sum()}, max SI {v2.SI.max():.0f})")
print(f"external rows kept {len(ext)} (actives {(ext.SI>0).sum()}, inactive-convention zeros {(ext.SI==0).sum()}, max SI {ext.SI.max():.0f})")
print(f"pool {NP}; tecovirimat-core aroyl6 rows: v2 {(v2.kind=='aroyl6').sum()} + ext {(ext.kind=='aroyl6').sum()}")

# ------------------------------------------------------------------ features (cached)
smi = list(pool.SMILES)
h = hashlib.sha1("|".join(smi).encode()).hexdigest()[:16]
cf = CACHE / f"feat_016_{h}.pkl"
if cf.exists():
    X, S, scaf = pickle.load(open(cf, "rb")); print("features loaded from cache")
else:
    print("building features for %d molecules ..." % NP, flush=True)
    mols = [Chem.MolFromSmiles(s) for s in smi]
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = [gen.GetFingerprint(m) for m in mols]
    S = np.array([DataStructs.BulkTanimotoSimilarity(f, fps) for f in fps], dtype=np.float32)
    X = np.array([np.concatenate([np.array(list(f), dtype=np.int8), np.array(list(MACCSkeys.GenMACCSKeys(m)), dtype=np.int8),
                  np.nan_to_num(np.array([d(m) for _, d in Descriptors._descList], dtype=float), posinf=0, neginf=0).clip(-1e6, 1e6)])
                  for m, f in zip(mols, fps)], dtype=np.float32)
    scaf = pd.factorize(pd.Series([MurckoScaffold.MurckoScaffoldSmiles(mol=m) if m else "" for m in mols]))[0]
    pickle.dump((X, S, scaf), open(cf, "wb"))
y_raw = pool.SI.values.astype(float); y_log = np.log10(np.clip(y_raw, 0.1, None)); act = y_raw > 0
W = pool.w.values; skel = pool.skel.values; is_v2 = (pool.src == "v2").values
src_id = pd.factorize(v2.strain.str.lower().str.strip() + "|" + v2.Culture.str.lower().str.strip())[0]
rng = lambda sd: np.random.RandomState(sd)
def splits(kind, sd):
    if kind == "random": return KFold(NFOLD, shuffle=True, random_state=sd).split(np.arange(NV))
    g = scaf[:NV] if kind == "scaffold-grouped" else src_id
    gg = pd.factorize(pd.Series(g))[0]; perm = rng(sd).permutation(gg.max() + 1)
    return GroupKFold(NFOLD).split(np.arange(NV), groups=perm[gg])

def train_rows(v2_train, va, augment):
    """training row indices into the pool; external rows sharing a validation SKELETON are dropped."""
    rows = list(v2_train)
    if augment:
        bad = set(skel[va]) - {None}
        rows += [i for i in range(NV, NP) if skel[i] not in bad]
    return np.array(rows, dtype=int)
def predict_hurdle(ti, vi, sd):
    """p_act * 10**yhat for rows vi (un-linked); returns the product and its parts."""
    ya = act[ti].astype(int)
    if ya.min() == ya.max():
        p = np.full(len(vi), float(ya.mean()))
    else:
        p = RandomForestClassifier(300, min_samples_leaf=2, max_features=0.3, random_state=sd, n_jobs=4
                                   ).fit(X[ti], ya, sample_weight=W[ti]).predict_proba(X[vi])[:, 1]
    ta = ti[act[ti]]
    if len(ta) < 10: return p, np.full(len(vi), 1.0)
    knn = []
    for i in vi:
        s = S[i, ta]; j = np.argsort(-s)[:K_NN]; w = s[j] ** 3 + 1e-6
        knn.append(float((w * y_log[ta][j]).sum() / w.sum()))
    rf = RandomForestRegressor(300, min_samples_leaf=2, max_features=0.3, random_state=sd, n_jobs=4
                               ).fit(X[ta], y_log[ta], sample_weight=W[ta]).predict(X[vi])
    return p, 10 ** ((np.array(knn) + rf) / 2)
def fit_link(v2_train, augment, sd):
    """a + b*(p*z) fitted on INNER OOF of the v2 training rows (zeros included); + its own expected MSE."""
    inner = np.full(len(v2_train), np.nan)
    for a, b in KFold(NFOLD, shuffle=True, random_state=sd).split(v2_train):
        va = v2_train[b]
        ti = train_rows(v2_train[a], va, augment)
        p, z = predict_hurdle(ti, va, sd)
        inner[b] = p * z
    yr = y_raw[v2_train]; cap = float(yr.max()); ok = np.isfinite(inner)
    q = inner[ok]; lo, hi = float(q.min()), float(q.max())
    A = np.c_[np.ones_like(q), q]; a0, b0 = np.linalg.lstsq(A, yr[ok], rcond=None)[0]
    if b0 < 0: a0, b0 = float(yr[ok].mean()), 0.0
    f = lambda v: np.clip(a0 + b0 * np.clip(v, lo, hi), 0.0, cap)
    return f, float(np.mean((yr[ok] - f(q)) ** 2)), cap, (a0, b0)

CANDS = ["const", "qsar010_v2", "qsar010_aug", "hurdle_v2", "hurdle_aug", "blend_aug"]
rows = []
for kind in ("random", "scaffold-grouped", "source-grouped"):
    P = {c: np.zeros(NV) for c in CANDS}; EM = {"hurdle_v2": 0.0, "hurdle_aug": 0.0}
    for sd in SEEDS:
        print(f"  [{kind}] seed {sd}", flush=True)
        for a, b in splits(kind, sd):
            v2_tr, va = np.asarray(a), np.asarray(b)
            cap = float(y_raw[v2_tr].max())
            P["const"][va] += y_raw[v2_tr].mean() / len(SEEDS)
            P["qsar010_v2"][va] += policy010(pool.iloc[v2_tr], pool.iloc[va], cap) / len(SEEDS)
            P["qsar010_aug"][va] += policy010(pool.iloc[train_rows(v2_tr, va, True)], pool.iloc[va], cap) / len(SEEDS)
            for nm, aug in (("hurdle_v2", False), ("hurdle_aug", True)):
                link, em, _, _ = fit_link(v2_tr, aug, sd)
                p, z = predict_hurdle(train_rows(v2_tr, va, aug), va, sd)
                P[nm][va] += link(p * z) / len(SEEDS)
                EM[nm] += em * len(va) / (NV * len(SEEDS))
    P["blend_aug"] = 0.5 * P["qsar010_aug"] + 0.5 * P["hurdle_aug"]
    out_i = int(np.argmax(y_raw[:NV])); keep = np.arange(NV) != out_i
    base = float(np.mean((y_raw[:NV] - P["const"]) ** 2)); base_k = float(np.mean((y_raw[:NV][keep] - P["const"][keep]) ** 2))
    for c in CANDS:
        mse = float(np.mean((y_raw[:NV] - P[c]) ** 2)); mse_k = float(np.mean((y_raw[:NV][keep] - P[c][keep]) ** 2))
        rows.append(dict(cv=kind, model=c, mse=mse, ratio=base / mse, mse_no_outlier=mse_k, ratio_no_outlier=base_k / mse_k,
                         calib_ratio=(mse / EM[c]) if c in EM else np.nan, mean_pred=float(P[c].mean()), max_pred=float(P[c].max())))
    pd.DataFrame(rows).to_csv(OUT / "cv_results.csv", index=False)
R = pd.DataFrame(rows)
print("\n=== raw-SI MSE on v2's 320 rows (ratio = const/model; >1 better) ===")
print(R.round(3).to_string(index=False))
h = R[R.cv == "source-grouped"].set_index("model")
print("\nHEADLINE (source-grouped, SI=36067 excluded):")
for c in CANDS: print(f"  {c:14s} {h.loc[c,'ratio_no_outlier']:.3f}x")

champ = h.loc["qsar010_v2", "ratio_no_outlier"]
best = max(("hurdle_aug", "blend_aug", "qsar010_aug"), key=lambda c: h.loc[c, "ratio_no_outlier"])
bv = h.loc[best, "ratio_no_outlier"]; cal = h.loc[best, "calib_ratio"]
cal = cal if np.isfinite(cal) else h.loc["hurdle_aug", "calib_ratio"]
print(f"\nGATE: best augmented = '{best}' at {bv:.3f}x | need >= {GATE_RATIO} and >= {GATE_REL}x of qsar010_v2 ({champ:.3f}x -> {GATE_REL*champ:.3f}x) | calibration {cal:.2f} (need <= {GATE_CALIB})")
if bv >= GATE_RATIO and bv >= GATE_REL * champ and cal <= GATE_CALIB:
    print(f"GATE PASSED -> fitting '{best}' on the full pool and writing submission_016.csv")
    te = pd.read_csv(ROOT / "data/test.csv", usecols=["index", "SMILES"])     # restricted columns never read
    rt = te.SMILES.map(describe); te["kind"] = [k for k, _ in rt]; te["feat"] = [f for _, f in rt]
    tmol = [Chem.MolFromSmiles(s) for s in te.SMILES]
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    tfp = [gen.GetFingerprint(m) if m else None for m in tmol]
    ok = np.array([m is not None for m in tmol])
    Xt = np.zeros((len(te), X.shape[1]), dtype=np.float32); St = np.zeros((len(te), NP), dtype=np.float32)
    pm = [Chem.MolFromSmiles(s) for s in pool.SMILES]
    pf = [gen.GetFingerprint(m) for m in pm]
    for i, (m, f) in enumerate(zip(tmol, tfp)):
        if m is None: continue
        Xt[i] = np.concatenate([np.array(list(f), dtype=np.int8), np.array(list(MACCSkeys.GenMACCSKeys(m)), dtype=np.int8),
                np.nan_to_num(np.array([d(m) for _, d in Descriptors._descList], dtype=float), posinf=0, neginf=0).clip(-1e6, 1e6)])
        St[i] = DataStructs.BulkTanimotoSimilarity(f, pf)
    print(f"  test molecules unparsed by RDKit: {int((~ok).sum())} -> they receive the constant")
    allp = np.arange(NP); cap = float(y_raw[:NV].max())
    link, _, _, ab = fit_link(np.arange(NV), True, SEEDS[0]); print("  link a=%.1f b=%.3f cap=%.0f" % (ab[0], ab[1], cap))
    Sv, Xv = S, X
    globals()["S"], globals()["X"] = np.vstack([S, St]), np.vstack([X, Xt])      # append test rows as prediction targets
    vi = np.arange(NP, NP + len(te))
    ps, zs = [], []
    for sd in SEEDS:
        p, z = predict_hurdle(allp, vi, sd); ps.append(p); zs.append(z)
    globals()["S"], globals()["X"] = Sv, Xv
    p_h = link(np.mean(ps, axis=0) * np.mean(zs, axis=0))
    p_q = policy010(pool, te, cap)
    pred = {"hurdle_aug": p_h, "qsar010_aug": p_q, "blend_aug": 0.5 * p_h + 0.5 * p_q}[best]
    pred = np.where(ok, pred, y_raw[:NV].mean())
    print("  test predictions: mean %.1f median %.1f min %.1f max %.1f ; rows > 1000: %d" % (pred.mean(), np.median(pred), pred.min(), pred.max(), int((pred > 1000).sum())))
    pd.DataFrame({"index": te["index"], "SI VACV": pred}).to_csv(OUT / "submission_016.csv", index=False)
    d = te[["index", "kind"]].copy(); d["p_hurdle"] = p_h; d["p_qsar"] = p_q; d["pred"] = pred
    d.to_csv(OUT / "test_predictions_detail.csv", index=False)
else:
    print("GATE NOT PASSED -> no submission written (as declared a priori).")
