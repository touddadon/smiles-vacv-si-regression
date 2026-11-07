"""017 – Direct raw-scale regression with heavy-tail losses (Tweedie / Poisson), no log transform at all.
Derives from 016 (same pool, same folds, same leakage guard).  Answers the team question: "given more data, could a
regressor model give an impact?"

WHY TWEEDIE.  Every model so far (012-016) predicts log10 SI and then back-transforms.  013 proved that step is where
we lose: fitted honestly, the log->raw link collapses toward a constant because log-scale rank skill does not carry
magnitude.  Our target is non-negative, zero-inflated (26% exact zeros under v2) and heavy-tailed — exactly the
distribution family Tweedie was designed for (compound Poisson-gamma: a point mass at zero plus a gamma tail).  A
Tweedie objective optimises the conditional MEAN on the raw scale directly, so there is no back-transformation and no
smearing factor to estimate.  Poisson (Tweedie p=1) and L2 are included as reference points.

MODELS (all LightGBM on the 016 feature matrix; grid and primary declared here before running):
  lgb_l2_aug          objective='regression'  (plain squared error = the naive thing)
  lgb_poisson_aug     objective='poisson'
  lgb_tweedie11_aug   objective='tweedie', variance_power=1.1   (near-Poisson)
  lgb_tweedie15_aug   objective='tweedie', variance_power=1.5   <-- PRIMARY, declared a priori (midpoint of the
                        valid range (1,2), the standard default for zero-inflated positive data)
  lgb_tweedie19_aug   objective='tweedie', variance_power=1.9   (near-gamma)
  lgb_tweedie15_v2    the primary, trained on v2 rows only -> isolates the external data's contribution again
Reference numbers carried over from 016 under identical folds/seeds: const 1.000, qsar010_v2 0.967, hurdle_aug 1.210.

Setup identical to 016 so the rows are comparable: evaluated on v2's 320 rows; external rows are extra training data;
external rows sharing an InChIKey SKELETON with the validation fold are dropped; weights v2 1.0 / strict 1.0 /
relaxed_cell_line 0.5; predictions clipped to [0, max SI of the v2 training fold].
CV: 5-fold x 3 seeds, random / scaffold-grouped / source-grouped.  HEADLINE = source-grouped, SI=36067-excluded ratio.
Calibration ratio (realised / own inner-OOF MSE) computed for the PRIMARY config under every scheme.

A-PRIORI GATE: write a submission only if the primary (or a fixed-power sibling that also beats it) reaches
  (a) >= 1.10x the constant on the headline, (b) >= 1.10x of 016's hurdle_aug (1.210 -> 1.331x), and
  (c) calibration ratio <= 1.5.  Otherwise write nothing.
Inputs: SMILES only as model input; v2 `SI VACV` + external `si` as targets; strain/Culture only for folds;
test.csv read with usecols (restricted CC50/IC50 never read).
Run: .venv/bin/python experiments/017_tweedie_direct_regression/run.py | tee experiments/017_tweedie_direct_regression/stdout.txt
"""
import warnings, pickle, hashlib; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.model_selection import KFold, GroupKFold
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator, MACCSkeys, Descriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Chem.inchi import MolToInchiKey
RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[2]; OUT = Path(__file__).resolve().parent
CACHE = ROOT / ".cache"; CACHE.mkdir(exist_ok=True)
SEEDS = (42, 7, 2024); NFOLD = 5
GATE_RATIO, GATE_REL, GATE_CALIB = 1.10, 1.10, 1.5
HURDLE_AUG_016 = 1.210                                 # 016's headline, identical folds/seeds
W_V2, W_STRICT, W_RELAXED = 1.0, 1.0, 0.5
PRIMARY = "lgb_tweedie15_aug"
LGB_BASE = dict(n_estimators=400, learning_rate=0.05, num_leaves=15, min_child_samples=10,
                feature_fraction=0.3, bagging_fraction=0.8, bagging_freq=1, verbose=-1, n_jobs=8)
CONFIGS = {                                            # name -> (objective kwargs, augment?)
    "lgb_l2_aug":        (dict(objective="regression"), True),
    "lgb_poisson_aug":   (dict(objective="poisson"), True),
    "lgb_tweedie11_aug": (dict(objective="tweedie", tweedie_variance_power=1.1), True),
    "lgb_tweedie15_aug": (dict(objective="tweedie", tweedie_variance_power=1.5), True),
    "lgb_tweedie19_aug": (dict(objective="tweedie", tweedie_variance_power=1.9), True),
    "lgb_tweedie15_v2":  (dict(objective="tweedie", tweedie_variance_power=1.5), False),
}

# ------------------------------------------------------------------ data (same assembly as 016)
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
pool = pd.concat([v2[["SMILES", "SI", "skel", "w"]].assign(src="v2"),
                  ext[["SMILES", "SI", "skel", "w"]].assign(src="ext")], ignore_index=True)
NV, NP = len(v2), len(pool)
print(f"v2 {NV} rows (zeros {(v2.SI==0).sum()}, max {v2.SI.max():.0f}) + external {len(ext)} rows -> pool {NP}")

smi = list(pool.SMILES)
cf = CACHE / f"feat_016_{hashlib.sha1('|'.join(smi).encode()).hexdigest()[:16]}.pkl"
if cf.exists():
    X, S, scaf = pickle.load(open(cf, "rb")); print("features loaded from 016's cache")
else:
    print("building features ...", flush=True)
    mols = [Chem.MolFromSmiles(s) for s in smi]
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = [gen.GetFingerprint(m) for m in mols]
    S = np.array([DataStructs.BulkTanimotoSimilarity(f, fps) for f in fps], dtype=np.float32)
    X = np.array([np.concatenate([np.array(list(f), dtype=np.int8), np.array(list(MACCSkeys.GenMACCSKeys(m)), dtype=np.int8),
                  np.nan_to_num(np.array([d(m) for _, d in Descriptors._descList], dtype=float), posinf=0, neginf=0).clip(-1e6, 1e6)])
                  for m, f in zip(mols, fps)], dtype=np.float32)
    scaf = pd.factorize(pd.Series([MurckoScaffold.MurckoScaffoldSmiles(mol=m) if m else "" for m in mols]))[0]
    pickle.dump((X, S, scaf), open(cf, "wb"))
y = pool.SI.values.astype(float); W = pool.w.values; skel = pool.skel.values
src_id = pd.factorize(v2.strain.str.lower().str.strip() + "|" + v2.Culture.str.lower().str.strip())[0]
rng = lambda sd: np.random.RandomState(sd)
def splits(kind, sd):
    if kind == "random": return KFold(NFOLD, shuffle=True, random_state=sd).split(np.arange(NV))
    g = scaf[:NV] if kind == "scaffold-grouped" else src_id
    gg = pd.factorize(pd.Series(g))[0]; perm = rng(sd).permutation(gg.max() + 1)
    return GroupKFold(NFOLD).split(np.arange(NV), groups=perm[gg])
def train_rows(v2_train, va, augment):
    rows = list(v2_train)
    if augment:
        bad = set(skel[va]) - {None}
        rows += [i for i in range(NV, NP) if skel[i] not in bad]
    return np.array(rows, dtype=int)
def fit_predict(ti, vi, kw, sd, cap):
    m = lgb.LGBMRegressor(random_state=sd, **LGB_BASE, **kw).fit(X[ti], y[ti], sample_weight=W[ti])
    return np.clip(m.predict(X[vi]), 0.0, cap)

rows = []
for kind in ("random", "scaffold-grouped", "source-grouped"):
    P = {c: np.zeros(NV) for c in CONFIGS}; P["const"] = np.zeros(NV); EM = 0.0
    for sd in SEEDS:
        print(f"  [{kind}] seed {sd}", flush=True)
        for a, b in splits(kind, sd):
            v2_tr, va = np.asarray(a), np.asarray(b); cap = float(y[v2_tr].max())
            P["const"][va] += y[v2_tr].mean() / len(SEEDS)
            for name, (kw, aug) in CONFIGS.items():
                P[name][va] += fit_predict(train_rows(v2_tr, va, aug), va, kw, sd, cap) / len(SEEDS)
            # calibration: the primary config's own inner-OOF MSE on this training fold
            kw, aug = CONFIGS[PRIMARY]; inner = np.zeros(len(v2_tr))
            for ia, ib in KFold(NFOLD, shuffle=True, random_state=sd).split(v2_tr):
                iv = v2_tr[ib]
                inner[ib] = fit_predict(train_rows(v2_tr[ia], iv, aug), iv, kw, sd, cap)
            EM += float(np.mean((y[v2_tr] - inner) ** 2)) * len(va) / (NV * len(SEEDS))
    out_i = int(np.argmax(y[:NV])); keep = np.arange(NV) != out_i
    base = float(np.mean((y[:NV] - P["const"]) ** 2)); base_k = float(np.mean((y[:NV][keep] - P["const"][keep]) ** 2))
    for c in ["const"] + list(CONFIGS):
        mse = float(np.mean((y[:NV] - P[c]) ** 2)); mse_k = float(np.mean((y[:NV][keep] - P[c][keep]) ** 2))
        rows.append(dict(cv=kind, model=c, mse=mse, ratio=base / mse, mse_no_outlier=mse_k, ratio_no_outlier=base_k / mse_k,
                         calib_ratio=(mse / EM) if c == PRIMARY else np.nan,
                         mean_pred=float(P[c].mean()), max_pred=float(P[c].max())))
    pd.DataFrame(rows).to_csv(OUT / "cv_results.csv", index=False)
R = pd.DataFrame(rows)
print("\n=== raw-SI MSE on v2's 320 rows (ratio = const/model; >1 better) ===")
print(R.round(3).to_string(index=False))
h = R[R.cv == "source-grouped"].set_index("model")
print(f"\nHEADLINE (source-grouped, SI=36067 excluded)   [016 reference: hurdle_aug {HURDLE_AUG_016:.3f}x]")
for c in ["const"] + list(CONFIGS): print(f"  {c:20s} {h.loc[c,'ratio_no_outlier']:.3f}x   mean pred {h.loc[c,'mean_pred']:.0f}")
need = max(GATE_RATIO, GATE_REL * HURDLE_AUG_016)
best = max(CONFIGS, key=lambda c: h.loc[c, "ratio_no_outlier"])
bv, cal = h.loc[best, "ratio_no_outlier"], h.loc[PRIMARY, "calib_ratio"]
print(f"\nGATE: best = '{best}' at {bv:.3f}x | need >= {need:.3f}x | primary calibration {cal:.2f} (need <= {GATE_CALIB})")
if bv >= need and cal <= GATE_CALIB:
    print(f"GATE PASSED -> refitting '{best}' on the full pool and writing submission_017.csv")
    te = pd.read_csv(ROOT / "data/test.csv", usecols=["index", "SMILES"])
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    tmol = [Chem.MolFromSmiles(s) for s in te.SMILES]; ok = np.array([m is not None for m in tmol])
    Xt = np.zeros((len(te), X.shape[1]), dtype=np.float32)
    for i, m in enumerate(tmol):
        if m is None: continue
        f = gen.GetFingerprint(m)
        Xt[i] = np.concatenate([np.array(list(f), dtype=np.int8), np.array(list(MACCSkeys.GenMACCSKeys(m)), dtype=np.int8),
                np.nan_to_num(np.array([d(m) for _, d in Descriptors._descList], dtype=float), posinf=0, neginf=0).clip(-1e6, 1e6)])
    kw, aug = CONFIGS[best]; cap = float(y[:NV].max())
    ti = np.arange(NP) if aug else np.arange(NV)
    pred = np.mean([np.clip(lgb.LGBMRegressor(random_state=sd, **LGB_BASE, **kw).fit(X[ti], y[ti], sample_weight=W[ti]).predict(Xt), 0.0, cap)
                    for sd in SEEDS], axis=0)
    pred = np.where(ok, pred, y[:NV].mean())
    print("  test predictions: mean %.1f median %.1f min %.1f max %.1f ; rows > 1000: %d"
          % (pred.mean(), np.median(pred), pred.min(), pred.max(), int((pred > 1000).sum())))
    pd.DataFrame({"index": te["index"], "SI VACV": pred}).to_csv(OUT / "submission_017.csv", index=False)
else:
    print("GATE NOT PASSED -> no submission written (as declared a priori).")
