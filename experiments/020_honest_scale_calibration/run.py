"""020 (backlog A3) – Estimate the prediction SCALE honestly, and test whether that estimate transfers.
Derives from 017/018 (two LB points on one parabola) and 019 (why the intercept was the error).

THE PROBLEM, now arithmetic rather than hypothesis.  017 and 018 are the SAME model submitted at two different
prediction scales: sigma_pred 336 (capped, LB 1,621,044) and 1496 (uncapped, LB 1,733,628).  Implied raw-scale
correlation 0.597 and 0.600 - identical.  So capping moves the scale and nothing else, and both points put the
optimum at sigma_pred ~= 850 -> MSE ~= 1.33e6.  The parabola is flat: scaling 018's predictions by k gives
1,459,250 (k=1.5), 1,357,082 (k=2.0), 1,313,186 (k=2.6, optimal), 1,331,623 (k=3.0).  So an approximate honest
estimate of k is worth most of the prize.  **k = 2.61 is leaderboard-derived and must NEVER enter a model.**

ROOT CAUSE (019's error).  Every link we fitted (013, 016, 019) was calibrated against v2 minus the SI=36067 row,
whose sigma is 475, while the real target's is 1421.  Excluding that row is correct for RANKING models and wrong
for fitting a SCALE.  And 019's link had an intercept, which raises the mean while compressing the spread; a pure
scale fixes both at once (k=2.6 takes 018's mean 79.9 -> 208 and sigma 336 -> 873).

ESTIMATOR (no intercept, declared a priori):   k_hat = sum(y*p) / sum(p**2)   over OOF predictions.

CANDIDATE CALIBRATION SETS (all declared a priori; dispersion measured before running):
  C1  v2, all rows                      n=320   mean 213.4  sigma 2063
  C2  v2, excl. SI=36067 (what we did)  n=319   mean 101.0  sigma  475   <- the bug
  C3  combined pool, all rows           n=1366  mean 490.4  sigma 7028
  C4  pool, excl. top 0.5% by SI        n=1359  mean  89.5  sigma  503
  C5  pool, actives only (SI>0)         n=823   mean 813.9  sigma 9040
  (test target, from 007's probes: mean 323.4, sigma 1421 - what we must match, used only as a post-hoc readout)

WHY THE EVALUATION MUST CHANGE.  No local set has the target's dispersion: v2-minus-outlier is 3x too narrow, the
pool is 5x too wide.  So instead of trusting a mis-dispersed proxy, this experiment measures the estimator itself:
for each held-out slice we compute that slice's REALISED optimal scale k_opt = sum(y*p)/sum(p**2), and ask how well
a k_hat fitted on the training side predicts it.  That is a direct test of transferability and needs no proxy.
  Primary report  : per-slice |log(k_hat / k_opt)| for each candidate set -> which calibration set transfers.
  Secondary report: raw MSE on the held-out slice at each k_hat (all rows, and excluding the slice's top 0.5%),
                    plus v2-only MSE with and without the SI=36067 row, for continuity with 010-019.
  Diagnostic      : sigma_pred and mean_pred of the final test predictions.

A-PRIORI SELECTION RULE: choose the calibration set whose k_hat has the smallest MEDIAN |log(k_hat/k_opt)| across
all held-out slices and both CV schemes (i.e. best transferability), ties broken toward the larger n.
A-PRIORI GATE for writing a submission: the chosen k_hat must be > 1.15 (otherwise the scaling is not worth a
submission), its fold-to-fold interquartile spread must be under a factor of 2 (otherwise we are guessing), and the
resulting test sigma_pred must exceed 018's 336 (otherwise nothing changed).

CV: outer 5-fold x 3 seeds over the POOL, grouped by InChIKey skeleton, and a second scheme grouped by provenance
(`doi` for external rows, `strain|Culture` for v2 rows).  Inner 5-fold for the OOF predictions k_hat is fitted on.
Model: 017/018's LightGBM Poisson, unchanged, weights v2 1.0 / strict 1.0 / relaxed 0.5, predictions clipped to the
training fold's max SI.
Inputs: SMILES only as model input; v2 `SI VACV` + external `si` as targets; provenance only to build folds.
test.csv is never read here - the submission is built by scaling 018's existing prediction file.
Run: .venv/bin/python experiments/020_honest_scale_calibration/run.py | tee experiments/020_honest_scale_calibration/stdout.txt
"""
import warnings, pickle, hashlib; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.model_selection import GroupKFold, KFold
from rdkit import Chem, RDLogger
from rdkit.Chem.inchi import MolToInchiKey
RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[2]; OUT = Path(__file__).resolve().parent
CACHE = ROOT / ".cache"
SEEDS = (42, 7, 2024); NFOLD = 5
W_V2, W_STRICT, W_RELAXED = 1.0, 1.0, 0.5
GATE_KMIN, GATE_IQR_FACTOR = 1.15, 2.0
LGB = dict(objective="poisson", n_estimators=400, learning_rate=0.05, num_leaves=15, min_child_samples=10,
           feature_fraction=0.3, bagging_fraction=0.8, bagging_freq=1, verbose=-1, n_jobs=8)

# ---------------------------------------------------------------- pool (identical assembly to 016-019)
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
v2["w"] = W_V2; ext["w"] = np.where(ext.pairing == "relaxed_cell_line", W_RELAXED, W_STRICT)
v2["prov"] = "v2|" + v2.strain.str.lower().str.strip() + "|" + v2.Culture.str.lower().str.strip()
ext["prov"] = np.where(ext.doi.notna(), "doi|" + ext.doi.astype(str),
                       np.where(ext.cell_line.notna(), "cl|" + ext.cell_line.astype(str), "ext|unknown"))
ext = ext.rename(columns={"smiles": "SMILES", "si": "SI"})
pool = pd.concat([v2[["SMILES", "SI", "skel", "w", "prov"]].assign(src="v2"),
                  ext[["SMILES", "SI", "skel", "w", "prov"]].assign(src="ext")], ignore_index=True)
NV, NP = len(v2), len(pool)
y = pool.SI.values.astype(float); W = pool.w.values
is_v2 = (pool.src == "v2").values
X, S, scaf = pickle.load(open(CACHE / f"feat_016_{hashlib.sha1('|'.join(pool.SMILES).encode()).hexdigest()[:16]}.pkl", "rb"))
skel_filled = pool.skel.where(pool.skel.notna(), pd.Series([f"na_{i}" for i in range(len(pool))], index=pool.index))
skel_id = pd.factorize(skel_filled)[0]
prov_id = pd.factorize(pool.prov)[0]
OUTLIER = int(np.argmax(y[:NV]))                                       # the SI=36067 row, inside v2
print(f"pool {NP} rows ({NV} v2 + {NP-NV} external); skeletons {skel_id.max()+1}, provenance groups {prov_id.max()+1}")
print(f"y: mean {y.mean():.1f} sigma {y.std():.1f} | v2 only: mean {y[:NV].mean():.1f} sigma {y[:NV].std():.1f}")

def cal_masks(rows):
    """candidate calibration sets, as boolean masks over the given row indices"""
    yy = y[rows]; v = is_v2[rows]
    m = {}
    m["C1_v2_all"] = v
    m["C2_v2_no_outlier"] = v & (rows != OUTLIER)
    m["C3_pool_all"] = np.ones(len(rows), bool)
    thr = np.quantile(yy, 0.995) if len(yy) > 10 else np.inf
    m["C4_pool_winsor"] = yy <= thr
    m["C5_pool_active"] = yy > 0
    return m
CALS = ["C1_v2_all", "C2_v2_no_outlier", "C3_pool_all", "C4_pool_winsor", "C5_pool_active"]
khat = lambda yy, pp: float((yy * pp).sum() / max((pp ** 2).sum(), 1e-12))

def splits(kind, sd):
    g = skel_id if kind == "skeleton-grouped" else prov_id
    gg = pd.factorize(pd.Series(g))[0]
    perm = np.random.RandomState(sd).permutation(gg.max() + 1)
    return GroupKFold(NFOLD).split(np.arange(NP), groups=perm[gg])

rows_k, rows_m = [], []
for kind in ("skeleton-grouped", "provenance-grouped"):
    for sd in SEEDS:
        print(f"  [{kind}] seed {sd}", flush=True)
        for fi, (tr_i, va_i) in enumerate(splits(kind, sd)):
            tr_i, va_i = np.asarray(tr_i), np.asarray(va_i)
            cap = float(y[tr_i].max())
            # --- inner OOF on the training rows, for fitting k_hat
            inner = np.zeros(len(tr_i))
            for ia, ib in KFold(NFOLD, shuffle=True, random_state=sd).split(tr_i):
                m = lgb.LGBMRegressor(random_state=sd, **LGB).fit(X[tr_i[ia]], y[tr_i[ia]], sample_weight=W[tr_i[ia]])
                inner[ib] = np.clip(m.predict(X[tr_i[ib]]), 0.0, cap)
            masks = cal_masks(tr_i)
            ks = {c: khat(y[tr_i][masks[c]], inner[masks[c]]) for c in CALS}
            # --- outer prediction and this slice's realised optimum
            m = lgb.LGBMRegressor(random_state=sd, **LGB).fit(X[tr_i], y[tr_i], sample_weight=W[tr_i])
            pv = np.clip(m.predict(X[va_i]), 0.0, cap); yv = y[va_i]
            k_opt = khat(yv, pv)
            wmask = yv <= np.quantile(yv, 0.995)
            k_opt_w = khat(yv[wmask], pv[wmask])
            for c in CALS:
                rows_k.append(dict(cv=kind, seed=sd, fold=fi, cal=c, k_hat=ks[c], k_opt=k_opt, k_opt_winsor=k_opt_w,
                                   log_err=abs(np.log(max(ks[c], 1e-9) / max(k_opt, 1e-9))),
                                   log_err_winsor=abs(np.log(max(ks[c], 1e-9) / max(k_opt_w, 1e-9)))))
            # --- MSE on the held-out slice at each k_hat (all rows, winsorised, and v2-only views)
            v2m = is_v2[va_i]; nov = v2m & (va_i != OUTLIER)
            for c in ["k=1"] + CALS:
                k = 1.0 if c == "k=1" else ks[c]
                e = (yv - k * pv) ** 2
                rows_m.append(dict(cv=kind, seed=sd, fold=fi, cal=c, k=k,
                                   mse_all=float(e.mean()), mse_winsor=float(e[wmask].mean()),
                                   mse_v2=float(e[v2m].mean()) if v2m.any() else np.nan,
                                   mse_v2_no_out=float(e[nov].mean()) if nov.any() else np.nan,
                                   sigma_pred=float((k * pv).std()), mean_pred=float((k * pv).mean())))
K = pd.DataFrame(rows_k); M = pd.DataFrame(rows_m)
K.to_csv(OUT / "k_estimates.csv", index=False); M.to_csv(OUT / "cv_results.csv", index=False)

print("\n=== k_hat per calibration set (across %d folds) ===" % (K.fold.nunique() * len(SEEDS) * 2))
g = K.groupby("cal").k_hat.agg(["median", lambda s: s.quantile(.25), lambda s: s.quantile(.75)])
g.columns = ["k_median", "q25", "q75"]; g["iqr_factor"] = g.q75 / g.q25.clip(lower=1e-9)
print(g.round(3).to_string())
print("\nrealised optimal k on the held-out slices: median %.3f (winsorised %.3f)"
      % (K.k_opt.median(), K.k_opt_winsor.median()))
print("\n=== PRIMARY: transferability, median |log(k_hat / k_opt)| (lower is better) ===")
t = K.groupby("cal")[["log_err", "log_err_winsor"]].median().sort_values("log_err")
print(t.round(3).to_string())
print("\n=== SECONDARY: held-out MSE ratio vs k=1, by view (higher is better) ===")
base = M[M.cal == "k=1"].set_index(["cv", "seed", "fold"])
out = []
for c in CALS:
    s = M[M.cal == c].set_index(["cv", "seed", "fold"])
    out.append(dict(cal=c, k_median=s.k.median(),
                    all=float((base.mse_all / s.mse_all).median()),
                    winsor=float((base.mse_winsor / s.mse_winsor).median()),
                    v2=float((base.mse_v2 / s.mse_v2).median()),
                    v2_no_out=float((base.mse_v2_no_out / s.mse_v2_no_out).median()),
                    sigma_pred=float(s.sigma_pred.median())))
print(pd.DataFrame(out).round(3).to_string(index=False))

# ---------------------------------------------------------------- a-priori selection + submission
best = t.index[0]
ks_full = {}
inner = np.zeros(NP)
for sd in SEEDS[:1]:
    for ia, ib in KFold(NFOLD, shuffle=True, random_state=sd).split(np.arange(NP)):
        m = lgb.LGBMRegressor(random_state=sd, **LGB).fit(X[ia], y[ia], sample_weight=W[ia])
        inner[ib] = np.clip(m.predict(X[ib]), 0.0, float(y[ia].max()))
masks = cal_masks(np.arange(NP))
for c in CALS: ks_full[c] = khat(y[masks[c]], inner[masks[c]])
print("\nk_hat refitted on ALL data (inner 5-fold OOF):", {c: round(v, 3) for c, v in ks_full.items()})
k_use = ks_full[best]; iqr = float(g.loc[best, "iqr_factor"])
print(f"\nSELECTED by the a-priori rule: {best}  ->  k_hat = {k_use:.3f}  (fold IQR factor {iqr:.2f})")
sub = pd.read_csv(ROOT / "experiments/018_ad_capped_poisson/submission_018_capped.csv")
p0 = sub["SI VACV"].values; p1 = k_use * p0
print(f"GATE: k_hat > {GATE_KMIN} ? {k_use > GATE_KMIN} | IQR factor < {GATE_IQR_FACTOR} ? {iqr < GATE_IQR_FACTOR} | sigma_pred {p1.std():.1f} > 336 ? {p1.std() > 336}")
if k_use > GATE_KMIN and iqr < GATE_IQR_FACTOR and p1.std() > 336:
    pd.DataFrame({"index": sub["index"], "SI VACV": p1}).to_csv(OUT / "submission_020.csv", index=False)
    print("GATE PASSED -> wrote submission_020.csv")
    print("  base (018, LB 1,621,044): mean %.1f sigma %.1f max %.1f" % (p0.mean(), p0.std(), p0.max()))
    print("  scaled x%.3f           : mean %.1f sigma %.1f max %.1f" % (k_use, p1.mean(), p1.std(), p1.max()))
    print("  post-hoc readout only (007 probes): target mean 323.4, sigma 1421; optimum sigma_pred ~850")
else:
    print("GATE NOT PASSED -> no submission written (as declared a priori).")
