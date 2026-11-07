"""005 – Does a leave-source-out CV reproduce the LB ordering (001 = 1.08e7 calibrated, 003 = 1.58e7 overconfident)?
Re-runs the 001 blend and the 003 stack (code reused read-only) under: random, scaffold-grouped, source-grouped CV.
Also reports each model's own-belief expected MSE vs realised OOF MSE (calibration ratio) -- the check that flagged 003 on LB.
Run: .venv/bin/python experiments/005_source_heldout_cv/run.py | tee experiments/005_source_heldout_cv/stdout.txt
"""
import importlib.util, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
ROOT = Path(__file__).resolve().parents[2]
def load(name, rel, cut=None):
    path = ROOT / rel; src = open(path).read()
    if cut: src = src.split(cut)[0]
    ns = {"__file__": str(path), "__name__": name}; exec(compile(src, str(path), "exec"), ns); return ns
e1 = load("e1", "experiments/001_baseline_source_lr_rf/run.py", cut="\nif __name__")
e3 = load("e3", "experiments/003_knn_in_source_stack/run.py", cut="rows = []\nschemes")
tr, te, y, s = e1["load"](); SENT = 1e4; C = y[s == 0].mean(); mask = y != y.max()
Xtr, Xte = e1["build_features"](tr, te); S_tr, _ = e1["source_onehot"](tr, te)
cols = e1["feature_sets"](Xtr.columns)["structure + meta"]; Xn = e1["to_numeric"](Xtr[cols])
gsc = np.array([e1["scaffold_of"](x) for x in tr.SMILES]); gsrc = pd.factorize(e3["src_tr"])[0]
SEEDS = [42, 7, 2024]
def p001(split):
    P = np.zeros(len(y))
    for sd in SEEDS:
        for ti, vi in split(sd):
            a = LogisticRegression(C=1.0, max_iter=2000).fit(S_tr.iloc[ti], s[ti]).predict_proba(S_tr.iloc[vi])[:, 1]
            b = e1["make_rf"](sd).fit(Xn[ti], s[ti]).predict_proba(Xn[vi])[:, 1]
            P[vi] += (a + b) / 2 / len(SEEDS)
    return P
schemes = {
 "random":           lambda sd: StratifiedKFold(5, shuffle=True, random_state=sd).split(Xn, s),
 "scaffold-grouped": lambda sd: StratifiedGroupKFold(5, shuffle=True, random_state=sd).split(Xn, s, gsc),
 "source-grouped":   lambda sd: StratifiedGroupKFold(5, shuffle=True, random_state=sd).split(Xn, s, gsrc),
}
rows = []
for sname, fn in schemes.items():
    for mname, p in [("001 blend", p001(fn)), ("003 stack", e3["cv_eval"](fn)["AVG (final)"])]:
        pred = p * SENT + (1 - p) * C; mse = np.mean((y - pred) ** 2); own = np.mean(p * (1 - p)) * (SENT - C) ** 2
        rows.append(dict(cv=sname, model=mname, AUC=roc_auc_score(s, p), MSE=mse, MSE_no_outlier=np.mean(((y - pred) ** 2)[mask]),
                         own_expected=own, realised_over_expected=np.mean(((y - pred) ** 2)[mask]) / own))
res = pd.DataFrame(rows); res.to_csv(Path(__file__).parent / "cv_results.csv", index=False)
pd.set_option("display.width", 200); print(res.round(3).to_string(index=False))
print("\nLB reference: 001 = 1.080e7 (LB/own-expected 0.81)   003 = 1.579e7 (LB/own-expected 3.90)")
