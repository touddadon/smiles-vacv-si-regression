"""Baseline: classify "has IC50 vs. no IC50" (== SI VACV is the 10000 sentinel) and turn the
probability into an MSE-optimal regression prediction:

    pred = p * 10000 + (1 - p) * C        (C = mean SI of rows that do have an IC50)

Features come ONLY from SMILES / strain / Culture (/ Title in one ablation).
The CC50_uM and IC50_uM_VACV columns are never used as features: IC50 NaN *is* the label in
train, and test.csv also ships those columns, so using them would be label leakage.

Run (from repo root):  .venv/bin/python experiments/001_baseline_source_lr_rf/run.py | tee experiments/001_baseline_source_lr_rf/stdout.txt
"""
import sys, warnings, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss, brier_score_loss
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from lightgbm import LGBMClassifier

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "useful_files"))
from features import featurize, scaffold_of  # noqa: E402  (provided by the team, unchanged)

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parent          # all outputs stay inside this experiment folder
CACHE = ROOT / ".cache"; CACHE.mkdir(exist_ok=True)   # shared, git-ignored feature cache
SENT = 10000.0
SEEDS = [42, 7, 2024]
NFOLD = 5
W_SRC = 0.5   # blend weight of the source-LR (fixed a priori, not tuned; 0.3-0.7 all within noise)


# ----------------------------------------------------------------------------- data
def load():
    tr = pd.read_csv(ROOT / "data/train.csv").rename(columns={"SI VACV": "SI"})
    te = pd.read_csv(ROOT / "data/test.csv")
    y = tr["SI"].astype(float).values
    s = (y == SENT).astype(int)                       # 1 = no IC50 (sentinel)
    assert (s == tr["IC50_uM_VACV"].isna().astype(int).values).all(), "label != IC50-missing"
    return tr, te, y, s


def build_features(tr, te):
    cache = CACHE / "features_v1.pkl"   # bump the suffix if features.py changes
    if cache.exists():
        return pd.read_pickle(cache)
    t = time.time()
    Xtr, Xte = featurize(tr), featurize(te)
    Xte = Xte.reindex(columns=Xtr.columns, fill_value=0)
    for c in ("culture", "title_style"):               # shared categorical vocab
        cats = sorted(set(Xtr[c]) | set(Xte[c]))
        Xtr[c] = pd.Categorical(Xtr[c], categories=cats)
        Xte[c] = pd.Categorical(Xte[c], categories=cats)
    pd.to_pickle((Xtr, Xte), cache)
    print(f"featurized in {time.time()-t:.0f}s -> {Xtr.shape[1]} cols")
    return Xtr, Xte


def feature_sets(cols):
    meta = [c for c in cols if c == "culture" or c.startswith(("strain_", "has_")) or c == "n_viruses_listed"]
    title = [c for c in cols if c.startswith("title_")]
    struct = [c for c in cols if c not in meta + title]
    return {
        "meta only (culture+strain)": meta,
        "structure only":             struct,
        "structure + meta":           struct + meta,
        "structure + meta + title":   struct + meta + title,
    }


# ----------------------------------------------------------------------------- source model
def source_onehot(tr, te):
    """One-hot of the exact (strain text | culture) string = proxy for the originating paper/assay.
    Whole sources have 0% or 100% missing IC50, so this is the strongest single signal."""
    key = lambda d: d["strain"].str.lower().str.strip() + " | " + d["Culture"].str.lower().str.strip()
    cats = sorted(set(key(tr)) | set(key(te)))
    f = lambda d: pd.get_dummies(pd.Categorical(key(d), categories=cats)).astype(float)
    return f(tr), f(te)


def oof_source_lr(S, s, y, groups):
    p = np.zeros(len(s)); pred = np.zeros(len(s))
    for seed in SEEDS:
        cv = StratifiedGroupKFold(n_splits=NFOLD, shuffle=True, random_state=seed)
        for ti, vi in cv.split(S, s, groups):
            pv = LogisticRegression(C=1.0, max_iter=2000).fit(S.iloc[ti], s[ti]).predict_proba(S.iloc[vi])[:, 1]
            p[vi] += pv / len(SEEDS)
    return p


# ----------------------------------------------------------------------------- models
def make_lgbm(seed):
    return LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=7, min_child_samples=8,
                          subsample=0.8, subsample_freq=1, colsample_bytree=0.3, reg_lambda=2.0,
                          random_state=seed, verbosity=-1, n_jobs=4)


def make_rf(seed):
    return RandomForestClassifier(n_estimators=500, min_samples_leaf=2, max_features="sqrt",
                                  random_state=seed, n_jobs=4)


def to_numeric(X):
    X = X.copy()
    for c in X.columns:
        if str(X[c].dtype) == "category":
            X[c] = X[c].cat.codes
    return X.values.astype(float)


def oof_predict(name, X, s, y, groups, calibrate):
    """Repeated scaffold-grouped CV. Returns OOF p and OOF MSE-pred (C from the train fold only)."""
    p = np.zeros(len(s)); pred = np.zeros(len(s))
    for seed in SEEDS:
        cv = StratifiedGroupKFold(n_splits=NFOLD, shuffle=True, random_state=seed)
        for ti, vi in cv.split(X, s, groups):
            if name == "rf":
                Xa, Xb = to_numeric(X.iloc[ti]), to_numeric(X.iloc[vi])
                mk = make_rf
            else:
                Xa, Xb = X.iloc[ti], X.iloc[vi]
                mk = make_lgbm
            model = mk(seed)
            if calibrate:   # Platt scaling fitted on inner scaffold-grouped folds of the TRAIN fold
                inner = list(StratifiedGroupKFold(3, shuffle=True, random_state=seed)
                             .split(Xa, s[ti], groups[ti]))
                model = CalibratedClassifierCV(model, method="sigmoid", cv=inner)
            model.fit(Xa, s[ti])
            pv = model.predict_proba(Xb)[:, 1]
            p[vi] += pv / len(SEEDS)
            C = y[ti][s[ti] == 0].mean()
            pred[vi] += (pv * SENT + (1 - pv) * C) / len(SEEDS)
    return p, pred


# ----------------------------------------------------------------------------- evaluation
def report(label, p, pred, s, y, base_mse):
    mse = np.mean((y - pred) ** 2)
    return dict(model=label, AUC=roc_auc_score(s, p), PR_AUC=average_precision_score(s, p),
                logloss=log_loss(s, np.clip(p, 1e-4, 1 - 1e-4)), Brier=brier_score_loss(s, p),
                MSE=mse, speedup_vs_const=base_mse / mse)


def main():
    tr, te, y, s = load()
    groups = np.array([scaffold_of(x) for x in tr["SMILES"]])
    Xtr, Xte = build_features(tr, te)
    print(f"train={len(tr)}  no-IC50 (sentinel)={s.sum()} ({s.mean():.1%})  scaffolds={len(set(groups))}")

    # reference points for MSE on raw SI
    C_all = y[s == 0].mean()
    base_mse = np.mean((y - y.mean()) ** 2)
    oracle = np.where(s == 1, SENT, C_all)
    print(f"mean SI of rows WITH IC50 = {C_all:.1f} (median {np.median(y[s==0]):.1f}, max {y[s==0].max():.0f})")
    print(f"MSE constant-mean baseline = {base_mse:.4e}")
    print(f"MSE oracle classifier + const C = {np.mean((y-oracle)**2):.4e} "
          f"({base_mse/np.mean((y-oracle)**2):.1f}x)  <- ceiling for a classifier-only model")
    print(f"MSE share of the sentinel rows under const-mean baseline: "
          f"{((y-y.mean())**2)[s==1].sum()/((y-y.mean())**2).sum():.1%}\n")

    rows, oofs = [], {}
    for fs_name, cols in feature_sets(Xtr.columns).items():
        for mname in ("lgbm", "rf"):
            for cal in (False, True):
                lab = f"{mname}{'+platt' if cal else ''} | {fs_name}"
                t = time.time()
                p, pred = oof_predict(mname, Xtr[cols], s, y, groups, cal)
                oofs[lab] = (p, pred)
                rows.append(report(lab, p, pred, s, y, base_mse))
                print(f"  {lab:55s} AUC={rows[-1]['AUC']:.3f} MSEx={rows[-1]['speedup_vs_const']:.2f} "
                      f"({time.time()-t:.0f}s)", flush=True)
    pd.set_option("display.width", 220, "display.max_colwidth", 80)

    # ---- source-LR and the final blend  (same seeds => same folds as the grid above)
    S_tr, S_te = source_onehot(tr, te)
    p_src = oof_source_lr(S_tr, s, y, groups)
    p_rf = oofs["rf | structure + meta"][0]
    blend = lambda a, b: W_SRC * a + (1 - W_SRC) * b
    mse_of = lambda p: p * SENT + (1 - p) * C_all
    rows.append(report("LogReg | source one-hot (strain|culture)", p_src, mse_of(p_src), s, y, base_mse))
    rows.append(report(f"BLEND {W_SRC:.1f}*sourceLR + {1-W_SRC:.1f}*RF(structure+meta)  <- final",
                       blend(p_src, p_rf), mse_of(blend(p_src, p_rf)), s, y, base_mse))
    res = pd.DataFrame(rows).sort_values("MSE")
    res.to_csv(OUT / "cv_results.csv", index=False)
    print("\nwith source model + blend:\n", res.head(6).round(4).to_string(index=False))
    # sensitivity of MSE to the constant C used for rows that DO have IC50
    pb = blend(p_src, p_rf)
    print("\nC sweep (final blend):", {c: round(float(np.mean((y - (pb*SENT + (1-pb)*c))**2)) / base_mse, 3)
                                       for c in (50, 100, 286, 600, 1000)}, "(MSE / const-mean MSE; lower is better)")

    # ---- fit on all training data -> test
    cols = feature_sets(Xtr.columns)["structure + meta"]
    p_rf_te = np.mean([make_rf(sd).fit(to_numeric(Xtr[cols]), s).predict_proba(to_numeric(Xte[cols]))[:, 1]
                       for sd in SEEDS], axis=0)
    p_src_te = LogisticRegression(C=1.0, max_iter=2000).fit(S_tr, s).predict_proba(S_te)[:, 1]
    pt = blend(p_src_te, p_rf_te)
    pred = pt * SENT + (1 - pt) * C_all
    lut = dict(zip(tr["SMILES"].str.strip(), y))          # exact SMILES seen in train -> reuse its value
    hit = te["SMILES"].str.strip().isin(lut)
    pred[hit.values] = te.loc[hit, "SMILES"].str.strip().map(lut).values
    pd.DataFrame({"index": te["index"], "SI VACV": pred}).to_csv(OUT / "submission_baseline.csv", index=False)
    pd.DataFrame({"index": te["index"], "p_no_ic50": pt}).to_csv(OUT / "test_probabilities.csv", index=False)
    print(f"wrote submission_baseline.csv  (exact-SMILES lookups: {hit.sum()}); "
          f"test mean p={pt.mean():.3f} (train prior {s.mean():.3f}); test rows with p>0.5: {(pt>0.5).sum()}")

    # ---- diagnostics for the 'what next' section
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    g = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fp = lambda smi: g.GetFingerprint(Chem.MolFromSmiles(smi))
    ftr = [fp(x) for x in tr["SMILES"]]; fte = [fp(x) for x in te["SMILES"]]
    nn_te = np.array([max(DataStructs.BulkTanimotoSimilarity(f, ftr)) for f in fte])
    nn_tr = np.array([sorted(DataStructs.BulkTanimotoSimilarity(f, ftr))[-2] for f in ftr])
    print(f"\nnearest-neighbour Tanimoto to train: test median={np.median(nn_te):.2f} "
          f"(<0.4: {(nn_te<0.4).mean():.0%}) | train-to-train median={np.median(nn_tr):.2f}")
    print("no-IC50 rate by culture (train, n>=8):")
    d = tr.assign(s=s, cult=Xtr["culture"].astype(str).values)
    print(d.groupby("cult").s.agg(["mean", "size"]).query("size>=8").sort_values("mean").round(2).to_string())
    print("no-IC50 rate by title style:")
    print(d.assign(ts=Xtr["title_style"].astype(str).values).groupby("ts").s.agg(["mean", "size"]).round(2).to_string())


if __name__ == "__main__":
    main()
