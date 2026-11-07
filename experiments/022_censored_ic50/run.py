"""022 (backlog A00c) – Censored IC50 regression: use the inactive rows as the potency BOUNDS they actually are.
Derives from 014 (CC50/IC50 decomposition), 018 (the Poisson base, LB 1,621,044), 020 (only correlation is left),
021 (assay conditions are not identifiable).

THE IDEA.  The inactive rows are not missing IC50 - they are right-censored: the compound showed no activity, so
IC50 > the highest concentration tested.  018's Poisson already uses them as `SI = 0` targets, but that throws away
the potency information in the bound.  A censored potency model can use all of them, roughly doubling the IC50
training set, and 020 established that raising correlation is the only honest lever we have left.

CENSORING BOUND - the assumption, stated up front.  The external dataset stamps `ic50_um = 10000` on every inactive
row; per 015 that is the organizers' placeholder, NOT a measurement, and the true highest-tested concentration is
nowhere in the data.  We therefore ESTIMATE the bound from the training fold only:
    bound_i = max(observed IC50 within the same provenance group)      [that paper's own tested range]
    fallback = 95th percentile of all observed IC50 in the training fold
This is an assumption, not a fact; the sensitivity arm `stack_obs` (identical model, censored rows omitted) exists
precisely so the contribution of the bounds can be read off separately.

CENSORED FIT (Tobit EM, no new dependency).  Fit log10 IC50 on observed rows plus censored rows carrying an
imputed value; then re-impute each censored row with the conditional expectation of a truncated normal,
    E[z | z > b] = mu + sigma * phi(a)/(1-Phi(a)),  a = (b-mu)/sigma,
using the current model's prediction as mu and the observed-row residual sd as sigma; iterate twice.  The imputation
is floored at the bound, so a censored compound is never credited with being potent.

TWO ARMS.  019 showed that converting a log prediction to the raw scale costs ranking, and 018 wins by predicting
the raw conditional mean directly.  So the primary arm keeps 018's structure and injects the potency information as
features rather than replacing the model:
  base        : Poisson on the fingerprint/descriptor matrix (= 018's configuration, the reference)
  stack_obs   : base + [logIC50_hat, logCC50_hat] as two extra descriptors, potency model on OBSERVED rows only
  stack_cens  : base + [logIC50_hat, logCC50_hat], potency model WITH the censored bounds   <-- PRIMARY
  comp_cens   : 014's composite, 10**(logCC50_hat - logIC50_hat), no-intercept raw scaling (secondary; 019 showed
                the intercept compresses, so it is omitted)
Stacked features are built from INNER out-of-fold predictions on the training rows, so no row ever sees its own
label through a feature.

EVALUATION.  Identical construction to 016-019 (NOT 020/021): folds over v2's 320 rows, external rows added to the
training pool and dropped if they share an InChIKey skeleton with the validation fold, weights 1.0/1.0/0.5.  This
keeps the headline comparable to 018's 1.711.  CV 5-fold x 3 seeds, source-grouped (strain|Culture) = HEADLINE and
skeleton-grouped.  Headline metric: source-grouped, SI=36067-excluded raw-MSE ratio.

A-PRIORI GATE: `stack_cens` must beat `base` by >= 5% on the source-grouped headline AND not degrade by more than
2% on skeleton-grouped, AND must beat `stack_obs` (otherwise the censored bounds added nothing and only the
decomposition did).  No mean-prediction veto (018's lesson).
RESTRICTED COLUMNS: v2's `CC50_uM`/`IC50_uM_VACV` are used ONLY as training targets on train rows, never as model
inputs - the same disclosure as 014.  test.csv's copies are never read (usecols is explicit).
Run: .venv/bin/python experiments/022_censored_ic50/run.py | tee experiments/022_censored_ic50/stdout.txt
"""
import warnings, pickle, hashlib; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
import lightgbm as lgb
from scipy.stats import norm
from sklearn.model_selection import GroupKFold, KFold
from rdkit import Chem, RDLogger
from rdkit.Chem.inchi import MolToInchiKey
RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[2]; OUT = Path(__file__).resolve().parent
CACHE = ROOT / ".cache"
SEEDS = (42, 7, 2024); NFOLD = 5; EM_ITERS = 2
GATE_REL, GATE_GUARD = 1.05, 0.98
W_V2, W_STRICT, W_RELAXED = 1.0, 1.0, 0.5
POIS = dict(objective="poisson", n_estimators=400, learning_rate=0.05, num_leaves=15, min_child_samples=10,
            feature_fraction=0.3, bagging_fraction=0.8, bagging_freq=1, verbose=-1, n_jobs=8)
L2 = dict(objective="regression", n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=10,
          feature_fraction=0.3, bagging_fraction=0.8, bagging_freq=1, verbose=-1, n_jobs=8)

# ---------------------------------------------------------------- pool, with IC50/CC50 as TARGETS only
v2 = pd.read_csv(ROOT / "data/train_v2.csv").rename(columns={"SI VACV": "SI"})
ext = pd.read_csv(ROOT / "data/vacv-si-dataset/vacv_si_train_ready.csv")
ext = ext[ext.pairing.isin(["strict", "relaxed_cell_line", "inactive"])].copy()
ext = ext.groupby(["inchikey", "doi", "cell_line", "pairing"], dropna=False, as_index=False).agg(
    smiles=("smiles", "first"), si=("si", "median"), ic50=("ic50_um", "median"),
    cc50=("cc50_um", "median"), ic_cens=("ic50_censored", "max"))
def ikey(s):
    m = Chem.MolFromSmiles(s); return MolToInchiKey(m) if m else None
v2["ik"] = v2.SMILES.map(ikey)
v2["skel"] = v2.ik.map(lambda k: k.split("-")[0] if isinstance(k, str) else None)
ext["skel"] = ext.inchikey.map(lambda k: k.split("-")[0] if isinstance(k, str) else None)
ext = ext[~ext.inchikey.isin(set(v2.ik.dropna()))].reset_index(drop=True)
v2["w"] = W_V2; ext["w"] = np.where(ext.pairing == "relaxed_cell_line", W_RELAXED, W_STRICT)
v2["prov"] = "v2|" + v2.strain.str.lower().str.strip() + "|" + v2.Culture.str.lower().str.strip()
ext["prov"] = np.where(ext.doi.notna(), "doi|" + ext.doi.astype(str), "cl|" + ext.cell_line.astype(str))
# IC50: observed where a real measurement exists; censored where the row is an inactive/placeholder row
v2_ic, v2_cc = v2.IC50_uM_VACV.values.astype(float), v2.CC50_uM.values.astype(float)
v2_ic_obs = np.isfinite(v2_ic) & (v2_ic > 0)
v2_ic_cens = ~v2_ic_obs & np.isfinite(v2_cc)                       # IC50 missing = inactive = right-censored
e_ic = ext.ic50.values.astype(float); e_cc = ext.cc50.values.astype(float)
e_is_inact = (ext.pairing == "inactive").values | (ext.ic_cens.fillna(0).values > 0)
e_ic_obs = np.isfinite(e_ic) & (e_ic > 0) & ~e_is_inact
e_ic_cens = e_is_inact
ext = ext.rename(columns={"smiles": "SMILES", "si": "SI"})
cols = ["SMILES", "SI", "skel", "w", "prov"]
pool = pd.concat([v2[cols], ext[cols]], ignore_index=True)
NV, NP = len(v2), len(pool)
y = pool.SI.values.astype(float); W = pool.w.values
ic = np.r_[v2_ic, e_ic]; cc = np.r_[v2_cc, e_cc]
ic_obs = np.r_[v2_ic_obs, e_ic_obs]; ic_cens = np.r_[v2_ic_cens, e_ic_cens]
cc_obs = np.isfinite(cc) & (cc > 0)
print(f"pool {NP} ({NV} v2 + {NP-NV} ext)")
print(f"IC50 observed {ic_obs.sum()} | IC50 right-censored {ic_cens.sum()}  -> censoring adds {100*ic_cens.sum()/max(ic_obs.sum(),1):.0f}% more rows")
print(f"CC50 observed {cc_obs.sum()}")
X, S, scaf = pickle.load(open(CACHE / f"feat_016_{hashlib.sha1('|'.join(pool.SMILES).encode()).hexdigest()[:16]}.pkl", "rb"))
skel = pool.skel.values
src_id = pd.factorize(v2.prov)[0]
OUTLIER = int(np.argmax(y[:NV]))

def est_bounds(rows):
    """censoring bound per row, from TRAINING rows only: that provenance group's max observed IC50."""
    obs = rows[ic_obs[rows]]
    gl = pd.Series(ic[obs]).groupby(pool.prov.values[obs]).max().to_dict()
    fb = float(np.percentile(ic[obs], 95)) if len(obs) else 100.0
    return np.array([gl.get(pool.prov.values[i], fb) for i in rows])

def fit_potency_models(tr_rows, sd, use_cens):
    """-> (IC50 model, CC50 model) on log10 targets; Tobit EM over the censored rows when use_cens."""
    o = tr_rows[ic_obs[tr_rows]]
    zo = np.log10(ic[o])
    if use_cens:
        c = tr_rows[ic_cens[tr_rows]]
        b = np.log10(np.clip(est_bounds(c) if len(c) else np.array([]), 1e-6, None)) if len(c) else np.array([])
        z = b.copy()                                                  # init at the bound
        for _ in range(EM_ITERS):
            Xs = np.vstack([X[o], X[c]]); ys = np.r_[zo, z]
            ws = np.r_[W[o], W[c]]
            m = lgb.LGBMRegressor(random_state=sd, **L2).fit(Xs, ys, sample_weight=ws)
            res = zo - m.predict(X[o]); sg = max(float(res.std()), 1e-3)
            mu = m.predict(X[c]); a = (b - mu) / sg
            lam = norm.pdf(a) / np.clip(1 - norm.cdf(a), 1e-6, None)   # truncated-normal mean
            z = np.maximum(b, mu + sg * lam)                           # never credited as potent
        Xs = np.vstack([X[o], X[c]]); ys = np.r_[zo, z]; ws = np.r_[W[o], W[c]]
    else:
        Xs, ys, ws = X[o], zo, W[o]
    mic = lgb.LGBMRegressor(random_state=sd, **L2).fit(Xs, ys, sample_weight=ws)
    cO = tr_rows[cc_obs[tr_rows]]
    mcc = lgb.LGBMRegressor(random_state=sd, **L2).fit(X[cO], np.log10(cc[cO]), sample_weight=W[cO])
    return mic, mcc
def fit_potency(tr_rows, vi_rows, sd, use_cens):
    mic, mcc = fit_potency_models(tr_rows, sd, use_cens)
    return mic.predict(X[vi_rows]), mcc.predict(X[vi_rows])

def train_rows(v2_tr, va):
    bad = set(skel[va]) - {None}
    return np.array(list(v2_tr) + [i for i in range(NV, NP) if skel[i] not in bad], dtype=int)
def splits(kind, sd):
    if kind == "source-grouped":
        gg = pd.factorize(pd.Series(src_id))[0]
        return GroupKFold(NFOLD).split(np.arange(NV), groups=np.random.RandomState(sd).permutation(gg.max() + 1)[gg])
    gg = pd.factorize(pd.Series(scaf[:NV]))[0]
    return GroupKFold(NFOLD).split(np.arange(NV), groups=np.random.RandomState(sd).permutation(gg.max() + 1)[gg])

CANDS = ["base", "stack_obs", "stack_cens", "comp_cens"]
rows = []
for kind in ("source-grouped", "skeleton-grouped"):
    P = {c: np.zeros(NV) for c in CANDS}; C = np.zeros(NV)
    for sd in SEEDS:
        print(f"  [{kind}] seed {sd}", flush=True)
        for a, b in splits(kind, sd):
            v2_tr, va = np.asarray(a), np.asarray(b)
            tr = train_rows(v2_tr, va); cap = float(y[v2_tr].max())
            C[va] += y[v2_tr].mean() / len(SEEDS)
            P["base"][va] += np.clip(lgb.LGBMRegressor(random_state=sd, **POIS).fit(X[tr], y[tr], sample_weight=W[tr]).predict(X[va]), 0, cap) / len(SEEDS)
            for nm, uc in (("stack_obs", False), ("stack_cens", True)):
                # inner OOF potency features on the training rows (never sees its own label)
                fi = np.zeros((len(tr), 2))
                for ia, ib in KFold(NFOLD, shuffle=True, random_state=sd).split(tr):
                    pi, pc = fit_potency(tr[ia], tr[ib], sd, uc); fi[ib, 0] = pi; fi[ib, 1] = pc
                pv_i, pv_c = fit_potency(tr, va, sd, uc)
                Xtr = np.hstack([X[tr], fi.astype(np.float32)])
                Xva = np.hstack([X[va], np.c_[pv_i, pv_c].astype(np.float32)])
                P[nm][va] += np.clip(lgb.LGBMRegressor(random_state=sd, **POIS).fit(Xtr, y[tr], sample_weight=W[tr]).predict(Xva), 0, cap) / len(SEEDS)
                if nm == "stack_cens":
                    # secondary: 014's composite with a no-intercept raw scaling fitted on the inner OOF
                    zin = 10 ** (fi[:, 1] - fi[:, 0]); k = float((y[tr] * zin).sum() / max((zin ** 2).sum(), 1e-9))
                    P["comp_cens"][va] += np.clip(k * 10 ** (pv_c - pv_i), 0, cap) / len(SEEDS)
    keep = np.arange(NV) != OUTLIER
    bb = float(np.mean((y[:NV] - C) ** 2)); bk = float(np.mean((y[:NV][keep] - C[keep]) ** 2))
    for c in CANDS:
        e = (y[:NV] - P[c]) ** 2
        rows.append(dict(cv=kind, model=c, mse=float(e.mean()), ratio=bb / float(e.mean()),
                         mse_no_outlier=float(e[keep].mean()), ratio_no_outlier=bk / float(e[keep].mean()),
                         mean_pred=float(P[c].mean()), sigma_pred=float(P[c].std())))
    pd.DataFrame(rows).to_csv(OUT / "cv_results.csv", index=False)
R = pd.DataFrame(rows)
print("\n=== raw-SI MSE on v2's 320 rows (ratio = const/model; >1 better) ===")
print(R.round(3).to_string(index=False))
H = R.set_index(["cv", "model"]).ratio_no_outlier
print("\n=== HEADLINE (outlier-excluded) ===   [018's comparable figure: 1.711]")
for c in CANDS: print("  %-12s source %.3f | skeleton %.3f" % (c, H[("source-grouped", c)], H[("skeleton-grouped", c)]))
bs, bk_ = H[("source-grouped", "base")], H[("skeleton-grouped", "base")]
s, k = H[("source-grouped", "stack_cens")], H[("skeleton-grouped", "stack_cens")]
so = H[("source-grouped", "stack_obs")]
passed = s >= GATE_REL * bs and k >= GATE_GUARD * bk_ and s > so
print(f"\nGATE stack_cens: source {s:.3f} vs need {GATE_REL*bs:.3f} | skeleton {k:.3f} vs floor {GATE_GUARD*bk_:.3f} | beats stack_obs ({so:.3f})? {s>so} -> {'PASS' if passed else 'FAIL'}")
if passed:
    print("GATE PASSED -> building submission_022.csv")
    te = pd.read_csv(ROOT / "data/test.csv", usecols=["index", "SMILES"])
    from rdkit.Chem import rdFingerprintGenerator, MACCSkeys, Descriptors
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    tm = [Chem.MolFromSmiles(s) for s in te.SMILES]; ok = np.array([m is not None for m in tm])
    Xt = np.zeros((len(te), X.shape[1]), dtype=np.float32)
    for i, m in enumerate(tm):
        if m is None: continue
        f = gen.GetFingerprint(m)
        Xt[i] = np.concatenate([np.array(list(f), dtype=np.int8), np.array(list(MACCSkeys.GenMACCSKeys(m)), dtype=np.int8),
                np.nan_to_num(np.array([d(m) for _, d in Descriptors._descList], dtype=float), posinf=0, neginf=0).clip(-1e6, 1e6)])
    allr = np.arange(NP); cap = float(y[:NV].max()); preds = []
    for sd in SEEDS:
        fi = np.zeros((NP, 2))                                        # inner OOF features for the training rows
        for ia, ib in KFold(NFOLD, shuffle=True, random_state=sd).split(allr):
            pi, pc = fit_potency(allr[ia], allr[ib], sd, True); fi[ib, 0] = pi; fi[ib, 1] = pc
        mic, mcc = fit_potency_models(allr, sd, True)                 # refit on everything, score the test matrix
        Xtr = np.hstack([X, fi.astype(np.float32)])
        Xte = np.hstack([Xt, np.c_[mic.predict(Xt), mcc.predict(Xt)].astype(np.float32)])
        m = lgb.LGBMRegressor(random_state=sd, **POIS).fit(Xtr, y, sample_weight=W)
        preds.append(np.clip(m.predict(Xte), 0.0, cap))
    pred = np.where(ok, np.mean(preds, axis=0), y[:NV].mean())
    print("  test predictions: mean %.1f median %.1f max %.1f sigma %.1f ; rows>1000 %d"
          % (pred.mean(), np.median(pred), pred.max(), pred.std(), int((pred > 1000).sum())))
    print("  018 base for comparison (LB 1,621,044): mean 79.9 sigma 336.0 max 2500")
    pd.DataFrame({"index": te["index"], "SI VACV": pred}).to_csv(OUT / "submission_022.csv", index=False)
else:
    print("GATE NOT PASSED -> no submission written (as declared a priori).")
