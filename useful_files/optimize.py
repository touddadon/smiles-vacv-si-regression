"""Honest nested-CV optimisation of the MSE-optimal rule.
Conclusion target: how much of the score is sentinel probability vs SI regression.
"""
import sys, warnings, numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from lightgbm import LGBMClassifier, LGBMRegressor
sys.path.insert(0, "/home/claude/vacv_si/src")
from features import featurize, scaffold_of
warnings.filterwarnings("ignore")

SCR = "/tmp/claude-0/-home-claude/67974e9f-db3b-5a06-99ab-a2ab15e14ea8/scratchpad"
NFOLD = 5
SEEDS = [42, 7, 2024]

def main():
    tr = pd.read_csv(f"{SCR}/train.csv").rename(columns={"SI VACV": "SI"})
    y = tr["SI"].astype(float).values
    is_sent = ((y == 10000.0) | (y == 0.0)).astype(int)       # 2-class target
    gr = np.array([scaffold_of(s) for s in tr["SMILES"]])
    X = featurize(tr)
    for c in ("culture", "title_style"):
        X[c] = X[c].astype("category")

    # ---- multi-seed OOF, 2-class sentinel prob with NESTED isotonic calibration
    Pc = np.zeros(len(y)); Rlg = np.zeros(len(y))
    for seed in SEEDS:
        P = np.zeros(len(y)); R = np.zeros(len(y))
        cvs = StratifiedGroupKFold(n_splits=NFOLD, shuffle=True, random_state=seed)
        for ti, vi in cvs.split(X, is_sent, gr):
            # inner split of the training fold to fit the calibrator honestly
            inner = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed)
            ii, ci = next(inner.split(X.iloc[ti], is_sent[ti], gr[ti]))
            ti_i, ti_c = ti[ii], ti[ci]
            mk = lambda: LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=15,
                        min_child_samples=5, subsample=0.8, subsample_freq=1,
                        colsample_bytree=0.3, reg_lambda=1.0, class_weight="balanced",
                        random_state=seed, verbosity=-1)
            raw_c = mk().fit(X.iloc[ti_i], is_sent[ti_i]).predict_proba(X.iloc[ti_c])[:, 1]
            iso = IsotonicRegression(out_of_bounds="clip").fit(raw_c, is_sent[ti_c])
            raw_v = mk().fit(X.iloc[ti], is_sent[ti]).predict_proba(X.iloc[vi])[:, 1]
            P[vi] = iso.predict(raw_v)

            g = ti[(is_sent[ti] == 0) & (y[ti] != 1.0)]
            yl = np.log10(np.clip(y[g], 1e-3, None))
            R[vi] = LGBMRegressor(n_estimators=600, learning_rate=0.03, num_leaves=15,
                     min_child_samples=5, subsample=0.8, subsample_freq=1,
                     colsample_bytree=0.3, reg_lambda=1.0,
                     random_state=seed, verbosity=-1).fit(X.iloc[g], yl).predict(X.iloc[vi])
        Pc += P / len(SEEDS); Rlg += R / len(SEEDS)

    mse = lambda p: float(np.mean((y - np.asarray(p, float)) ** 2))
    base = mse(np.full(len(y), y.mean()))
    nonsent = y[is_sent == 0]
    print(f"baseline (constant mean) MSE = {base:.4e}")
    print(f"non-sentinel rows: n={len(nonsent)}  mean={nonsent.mean():.1f}  median={np.median(nonsent):.2f}")
    print(f"calibrated p(sent): sentinel rows mean={Pc[is_sent==1].mean():.3f}  "
          f"others mean={Pc[is_sent==0].mean():.3f}\n")

    # ---- sweep the single most important scalar: the constant for non-sentinel rows
    print("  (1) constant C for non-sentinel component, prob-weighted")
    best = (1e99, None)
    for C in [5, 10, 20, 40, 80, 150, 250, 339.6, 450, 600, 900]:
        m = mse(Pc*10000.0 + (1-Pc)*C)
        flag = ""
        if m < best[0]: best = (m, C); flag = ""
        print(f"      C={C:7.1f}  MSE={m:.4e}  {base/m:5.2f}x")
    print(f"      -> best C={best[1]}  MSE={best[0]:.4e}  {base/best[0]:.2f}x\n")

    # ---- does the regressor add anything on top? blend weight alpha
    print("  (2) blend alpha*10^regressor + (1-alpha)*bestC  for the non-sentinel part")
    Rraw = 10 ** Rlg
    for a in [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]:
        comp = a*Rraw + (1-a)*best[1]
        m = mse(Pc*10000.0 + (1-Pc)*comp)
        print(f"      alpha={a:4.2f}  MSE={m:.4e}  {base/m:5.2f}x")
    print()

    # ---- how much is left on the table purely from sentinel probability?
    print("  (3) sensitivity to sentinel-probability quality (constant C fixed at best)")
    for lab, p in [("current calibrated model", Pc),
                   ("shrunk halfway to oracle", 0.5*Pc + 0.5*is_sent),
                   ("ORACLE p(sent) in {0,1}", is_sent.astype(float))]:
        m = mse(p*10000.0 + (1-p)*best[1])
        print(f"      {lab:28} MSE={m:.4e}  {base/m:5.2f}x")
    print()
    print("  (4) oracle with perfect sentinel AND perfect non-sentinel value")
    orc = np.where(is_sent == 1, np.where(y == 0.0, 0.0, 10000.0), y)
    print(f"      {'PERFECT':28} MSE={mse(orc):.4e}")

if __name__ == "__main__":
    main()
