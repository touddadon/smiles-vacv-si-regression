"""Production pipeline, MSE-optimal under raw-SI mean squared error.

Reduction: the task is a CALIBRATED BINARY CLASSIFICATION of the sentinel class.
  pred = p_sent * 10000 + (1 - p_sent) * C
SI regression contributes nothing under this metric (verified: alpha=0 optimal).
Features: SMILES + strain + Culture + Title only. CC50/IC50 never read as features.
"""
import sys, warnings, numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score, brier_score_loss
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
sys.path.insert(0, "/home/claude/vacv_si/src")
from features import featurize, scaffold_of
warnings.filterwarnings("ignore")

SCR   = "/tmp/claude-0/-home-claude/67974e9f-db3b-5a06-99ab-a2ab15e14ea8/scratchpad"
NFOLD = 5
SEEDS = [42, 7, 2024, 1337, 99]
C_NONSENT = 600.0          # tuned on CV; MSE is flat in C from ~150 to ~900

def lgb(seed):
    return LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=15,
                          min_child_samples=5, subsample=0.8, subsample_freq=1,
                          colsample_bytree=0.3, reg_lambda=1.0,
                          class_weight="balanced", random_state=seed, verbosity=-1)

def cat(seed, cat_idx):
    return CatBoostClassifier(iterations=500, learning_rate=0.05, depth=4,
                              l2_leaf_reg=6.0, auto_class_weights="Balanced",
                              random_seed=seed, verbose=0, cat_features=cat_idx)

def main():
    tr = pd.read_csv(f"{SCR}/train.csv").rename(columns={"SI VACV": "SI"})
    te = pd.read_csv(f"{SCR}/test.csv")
    y  = tr["SI"].astype(float).values
    s  = ((y == 10000.0) | (y == 0.0)).astype(int)
    gr = np.array([scaffold_of(x) for x in tr["SMILES"]])

    print("featurizing...", flush=True)
    Xtr, Xte = featurize(tr), featurize(te)
    Xte = Xte.reindex(columns=Xtr.columns, fill_value=0)
    CATS = ["culture", "title_style"]
    for c in CATS:
        Xtr[c] = Xtr[c].astype(str); Xte[c] = Xte[c].astype(str)
    cat_idx = [Xtr.columns.get_loc(c) for c in CATS]
    Xtr_l, Xte_l = Xtr.copy(), Xte.copy()
    for c in CATS:
        cc = pd.api.types.union_categoricals(
            [pd.Categorical(Xtr[c]), pd.Categorical(Xte[c])]).categories
        Xtr_l[c] = pd.Categorical(Xtr[c], categories=cc)
        Xte_l[c] = pd.Categorical(Xte[c], categories=cc)

    oof = np.zeros(len(y)); test_p = np.zeros(len(te)); n = 0
    for seed in SEEDS:
        cvs = StratifiedGroupKFold(n_splits=NFOLD, shuffle=True, random_state=seed)
        o = np.zeros(len(y))
        for ti, vi in cvs.split(Xtr, s, gr):
            inner = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed)
            ii, ci = next(inner.split(Xtr.iloc[ti], s[ti], gr[ti]))
            ti_i, ti_c = ti[ii], ti[ci]
            rc = 0.5*lgb(seed).fit(Xtr_l.iloc[ti_i], s[ti_i]).predict_proba(Xtr_l.iloc[ti_c])[:,1] \
               + 0.5*cat(seed, cat_idx).fit(Xtr.iloc[ti_i], s[ti_i]).predict_proba(Xtr.iloc[ti_c])[:,1]
            iso = IsotonicRegression(out_of_bounds="clip").fit(rc, s[ti_c])
            rv = 0.5*lgb(seed).fit(Xtr_l.iloc[ti], s[ti]).predict_proba(Xtr_l.iloc[vi])[:,1] \
               + 0.5*cat(seed, cat_idx).fit(Xtr.iloc[ti], s[ti]).predict_proba(Xtr.iloc[vi])[:,1]
            o[vi] = iso.predict(rv)
        oof += o; n += 1

        # full-fit for test, calibrator from a held-out slice
        inner = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed)
        ii, ci = next(inner.split(Xtr, s, gr))
        rc = 0.5*lgb(seed).fit(Xtr_l.iloc[ii], s[ii]).predict_proba(Xtr_l.iloc[ci])[:,1] \
           + 0.5*cat(seed, cat_idx).fit(Xtr.iloc[ii], s[ii]).predict_proba(Xtr.iloc[ci])[:,1]
        iso = IsotonicRegression(out_of_bounds="clip").fit(rc, s[ci])
        rt = 0.5*lgb(seed).fit(Xtr_l, s).predict_proba(Xte_l)[:,1] \
           + 0.5*cat(seed, cat_idx).fit(Xtr, s).predict_proba(Xte)[:,1]
        test_p += iso.predict(rt)
    oof /= n; test_p /= n

    mse = lambda p: float(np.mean((y - np.asarray(p, float))**2))
    base = mse(np.full(len(y), y.mean()))
    pred_oof = oof*10000.0 + (1-oof)*C_NONSENT
    print(f"\n[sentinel binary task]  AUC={roc_auc_score(s, oof):.4f}  "
          f"Brier={brier_score_loss(s, oof):.4f}")
    print(f"   mean p | sentinel={oof[s==1].mean():.3f}  | non-sentinel={oof[s==0].mean():.3f}")
    print(f"\n[MSE on raw SI]  baseline(const mean)={base:.4e}")
    print(f"                 this model           ={mse(pred_oof):.4e}   {base/mse(pred_oof):.2f}x")
    orc = s*10000.0 + (1-s)*C_NONSENT
    print(f"                 ORACLE sentinel      ={mse(orc):.4e}   {base/mse(orc):.2f}x  <- ceiling")

    pred = test_p*10000.0 + (1-test_p)*C_NONSENT
    lut = {x.strip(): v for x, v in zip(tr["SMILES"], y)}
    hits = 0
    for i, x in enumerate(te["SMILES"].astype(str)):
        if x.strip() in lut:
            pred[i] = lut[x.strip()]; hits += 1
    pd.DataFrame({"index": te["index"], "SI VACV": pred}).to_csv("submission.csv", index=False)
    print(f"\nwrote submission.csv  (exact-SMILES lookups: {hits})")
    print(f"   test p(sent): mean={test_p.mean():.3f}  >0.5: {(test_p>0.5).sum()}  "
          f"implied sentinel count={test_p.sum():.0f} / {len(te)}")

if __name__ == "__main__":
    main()
