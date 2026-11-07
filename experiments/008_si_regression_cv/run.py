"""008 – Can a structure/source regressor beat the constant on raw SI?  (the LB target is small-valued & heavy-tailed, see 007)
Train rows used: the 239 with a real SI (the 10000 sentinel rows are excluded; they are not in the LB target).
Metric: OOF MSE on raw SI vs the in-fold-mean constant (ratio <1 = better). Reported with and without the single SI=36067 row.
CV: random, scaffold-grouped, source-grouped (3 seeds).  Features: SMILES-derived + strain/Culture only.
Run: .venv/bin/python experiments/008_si_regression_cv/run.py | tee experiments/008_si_regression_cv/stdout.txt
"""
import importlib.util, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import KFold, GroupKFold
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
ROOT = Path(__file__).resolve().parents[2]
path = ROOT / "experiments/001_baseline_source_lr_rf/run.py"; ns = {"__file__": str(path), "__name__": "e1"}
exec(compile(open(path).read().split("\nif __name__")[0], str(path), "exec"), ns)
tr, te, y_all, s_all = ns["load"](); Xtr, Xte = ns["build_features"](tr, te)
keep = np.where(s_all == 0)[0]; y = y_all[keep]; n = len(y)
cols = ns["feature_sets"](Xtr.columns)["structure + meta"]; X = ns["to_numeric"](Xtr[cols])[keep]
Xs = ns["to_numeric"](Xtr[[c for c in cols if not c.startswith("ecfp_")]])[keep]
gsc = np.array([ns["scaffold_of"](x) for x in tr.SMILES])[keep]
src = (tr.strain.str.lower().str.strip() + "|" + tr.Culture.str.lower().str.strip()).values[keep]
big = y == y.max()
print(f"n={n}  mean={y.mean():.1f} median={np.median(y):.1f} std={y.std():.0f} max={y.max():.0f}  rows>1000: {(y>1000).sum()}  rows>100: {(y>100).sum()}")
splits = {"random": lambda sd: KFold(5, shuffle=True, random_state=sd).split(X),
          "scaffold-grouped": lambda sd: GroupKFold(5).split(X, groups=pd.factorize(gsc)[0] if sd == 42 else
                              pd.factorize(pd.Series(gsc).sample(frac=1, random_state=sd).values)[0][np.argsort(pd.Series(gsc).sample(frac=1, random_state=sd).index.values)]),
          "source-grouped": lambda sd: GroupKFold(5).split(X, groups=pd.factorize(src)[0])}
SEEDS = [42, 7, 2024]
def models(sd):
    return {"RF raw": lambda a, b, c: RandomForestRegressor(300, min_samples_leaf=3, max_features=0.3, random_state=sd, n_jobs=4).fit(X[a], y[a]).predict(X[c]),
            "RF log->exp": lambda a, b, c: np.expm1(RandomForestRegressor(300, min_samples_leaf=3, max_features=0.3, random_state=sd, n_jobs=4).fit(X[a], np.log1p(y[a])).predict(X[c])),
            "ExtraTrees raw (no ecfp)": lambda a, b, c: ExtraTreesRegressor(300, min_samples_leaf=5, max_features=0.5, random_state=sd, n_jobs=4).fit(Xs[a], y[a]).predict(Xs[c]),
            "median": lambda a, b, c: np.full(len(c), np.median(y[a]))}
rows = []
for sname, fn in splits.items():
    acc = {}
    for sd in SEEDS:
        if sname == "source-grouped" and sd != 42: continue         # deterministic
        for ti, vi in fn(sd):
            mu = y[ti].mean(); base = np.full(len(vi), mu)
            for mn, f in models(sd).items():
                p = f(ti, None, vi)
                for lam in (1.0, 0.5, 0.25):
                    acc.setdefault((mn, lam), np.zeros(n)); acc[(mn, lam)][vi] += (mu + lam * (p - mu)) / (1 if sname == "source-grouped" else len(SEEDS))
            acc.setdefault(("mean", 1.0), np.zeros(n)); acc[("mean", 1.0)][vi] += mu / (1 if sname == "source-grouped" else len(SEEDS))
    b = np.mean((y - acc[("mean", 1.0)]) ** 2); b2 = np.mean(((y - acc[("mean", 1.0)]) ** 2)[~big])
    for (mn, lam), p in acc.items():
        if mn == "mean": continue
        rows.append(dict(cv=sname, model=mn, shrink=lam, MSE_ratio=np.mean((y - p) ** 2) / b, MSE_ratio_no_outlier=np.mean(((y - p) ** 2)[~big]) / b2,
                         corr=np.corrcoef(p, y)[0, 1]))
res = pd.DataFrame(rows); res.to_csv(Path(__file__).parent / "cv_results.csv", index=False)
pd.set_option("display.width", 200)
for sname in splits: print(f"\n== {sname}  (ratio vs in-fold mean; <1 better)"); print(res[res.cv == sname].drop(columns="cv").sort_values("MSE_ratio_no_outlier").round(3).head(8).to_string(index=False))
