"""Staged model: 3-class head {sentinel10000, trivial1.0, genuine} + log-SI regressor.
Features: SMILES-derived + strain/Culture only.  CC50/IC50 never used.
"""
import sys, warnings, numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import mean_squared_error, accuracy_score, f1_score
from lightgbm import LGBMClassifier, LGBMRegressor
sys.path.insert(0, "/home/claude/vacv_si/src")
from features import featurize, scaffold_of
warnings.filterwarnings("ignore")

SENT_HI, SENT_LO, TRIVIAL = 10000.0, 0.0, 1.0
SEED, NFOLD = 42, 5

def label_class(si):
    if abs(si - SENT_HI) < 1e-6: return 0   # inactive sentinel
    if abs(si - SENT_LO) < 1e-6: return 2   # CC50-missing sentinel
    if abs(si - TRIVIAL) < 1e-6: return 3   # trivial ratio
    return 1                                 # genuine

def main():
    tr = pd.read_csv("/tmp/claude-0/-home-claude/67974e9f-db3b-5a06-99ab-a2ab15e14ea8/scratchpad/train.csv")
    te = pd.read_csv("/tmp/claude-0/-home-claude/67974e9f-db3b-5a06-99ab-a2ab15e14ea8/scratchpad/test.csv")
    tr = tr.rename(columns={"SI VACV": "SI"})

    y_si  = tr["SI"].astype(float).values
    y_cls = np.array([label_class(v) for v in y_si])
    groups = np.array([scaffold_of(s) for s in tr["SMILES"]])

    print(f"train={len(tr)} test={len(te)}  classes: "
          f"sent10000={np.sum(y_cls==0)} genuine={np.sum(y_cls==1)} "
          f"sent0={np.sum(y_cls==2)} trivial1={np.sum(y_cls==3)}")
    print(f"unique scaffolds: {len(set(groups))}")

    print("featurizing...", flush=True)
    Xtr = featurize(tr); Xte = featurize(te)
    Xte = Xte.reindex(columns=Xtr.columns, fill_value=0)
    for col in ("culture", "title_style"):
        Xtr[col] = Xtr[col].astype("category"); Xte[col] = Xte[col].astype("category")
        cc = pd.api.types.union_categoricals([Xtr[col], Xte[col]]).categories
        Xtr[col] = Xtr[col].cat.set_categories(cc)
        Xte[col] = Xte[col].cat.set_categories(cc)
    print(f"features: {Xtr.shape[1]}")

    # ---- collapse rare sentinel class 2 into 0 for CV stability
    y3 = np.where(y_cls == 2, 0, y_cls)

    # ---------- Stage 1: classifier ----------
    cv = StratifiedGroupKFold(n_splits=NFOLD, shuffle=True, random_state=SEED)
    oof_p = np.zeros((len(tr), 3))
    for k, (ti, vi) in enumerate(cv.split(Xtr, y3, groups)):
        clf = LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=15,
                             min_child_samples=5, subsample=0.8, subsample_freq=1,
                             colsample_bytree=0.3, reg_lambda=1.0,
                             objective="multiclass", num_class=3, class_weight="balanced",
                             random_state=SEED, verbosity=-1)
        clf.fit(Xtr.iloc[ti], y3[ti])
        oof_p[vi] = clf.predict_proba(Xtr.iloc[vi])
    oof_c = oof_p.argmax(1)
    print(f"\n[Stage 1] scaffold-grouped CV  acc={accuracy_score(y3, oof_c):.3f}  "
          f"macroF1={f1_score(y3, oof_c, average='macro'):.3f}")
    for c, nm in [(0, "sentinel10000"), (1, "genuine"), (2, "trivial1.0")]:
        mask = y3 == c
        if mask.sum():
            print(f"    {nm:15} n={mask.sum():3}  recall={ (oof_c[mask]==c).mean():.3f}")

    # ---------- Stage 2: regressor on genuine ----------
    gm = y3 == 1
    ylog = np.log10(np.clip(y_si[gm], 1e-3, None))
    Xg, gg = Xtr[gm], groups[gm]
    from sklearn.model_selection import GroupKFold
    oof_r = np.zeros(gm.sum())
    for ti, vi in GroupKFold(n_splits=NFOLD).split(Xg, ylog, gg):
        rg = LGBMRegressor(n_estimators=600, learning_rate=0.03, num_leaves=15,
                           min_child_samples=5, subsample=0.8, subsample_freq=1,
                           colsample_bytree=0.3, reg_lambda=1.0,
                           random_state=SEED, verbosity=-1)
        rg.fit(Xg.iloc[ti], ylog[ti])
        oof_r[vi] = rg.predict(Xg.iloc[vi])
    rmse_log = mean_squared_error(ylog, oof_r) ** 0.5
    base_log = mean_squared_error(ylog, np.full_like(ylog, ylog.mean())) ** 0.5
    print(f"\n[Stage 2] genuine-only log10(SI) RMSE={rmse_log:.3f}  "
          f"(mean-baseline {base_log:.3f}, R2={1-(rmse_log/base_log)**2:.3f})")

    # ---------- combined, in log space ----------
    comb = np.where(oof_c == 0, np.log10(SENT_HI),
           np.where(oof_c == 2, 0.0, np.nan))
    gi = np.where(gm)[0]
    full = np.full(len(tr), np.nan)
    full[gi] = oof_r
    comb = np.where(np.isnan(comb), full, comb)
    comb = np.where(np.isnan(comb), np.log10(np.median(y_si[gm])), comb)
    true_log = np.log10(np.clip(y_si, 1e-3, None))
    print(f"\n[Combined] full-set log10(SI) RMSE={mean_squared_error(true_log, comb)**0.5:.3f}")
    print(f"[Combined] predict-median baseline  ={mean_squared_error(true_log, np.full_like(true_log, np.median(true_log)))**0.5:.3f}")

    # ---------- fit full, predict test ----------
    clf = LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=15,
                         min_child_samples=5, subsample=0.8, subsample_freq=1,
                         colsample_bytree=0.3, reg_lambda=1.0,
                         objective="multiclass", num_class=3, class_weight="balanced",
                         random_state=SEED, verbosity=-1).fit(Xtr, y3)
    rg = LGBMRegressor(n_estimators=600, learning_rate=0.03, num_leaves=15,
                       min_child_samples=5, subsample=0.8, subsample_freq=1,
                       colsample_bytree=0.3, reg_lambda=1.0,
                       random_state=SEED, verbosity=-1).fit(Xg, ylog)
    pc = clf.predict(Xte); pr = rg.predict(Xte)
    pred = np.where(pc == 0, SENT_HI, np.where(pc == 2, TRIVIAL, 10 ** pr))

    # free wins: exact-SMILES lookup from train
    lut = {s.strip(): v for s, v in zip(tr["SMILES"], y_si)}
    hits = 0
    for i, s in enumerate(te["SMILES"].astype(str)):
        if s.strip() in lut:
            pred[i] = lut[s.strip()]; hits += 1

    out = pd.DataFrame({"index": te["index"], "SI VACV": pred})
    out.to_csv("/home/claude/vacv_si/submission.csv", index=False)
    print(f"\nwrote submission.csv  (exact-SMILES lookups applied: {hits})")
    print(f"  test class split: sentinel10000={np.sum(pc==0)} genuine={np.sum(pc==1)} trivial={np.sum(pc==2)}")

if __name__ == "__main__":
    main()
