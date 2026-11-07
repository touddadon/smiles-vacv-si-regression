"""003 – Analog-series + source features, stacked (derives from 001; motivated by 002).

Idea: the test set sits close to train (median NN Tanimoto 0.71) and sources are almost label-pure, so the
label of the nearest *same-source* train analog (and how similar it is) should give sharp probabilities.
Features per row, computed leave-one-out against the reference set (no self leakage):
  smoothed source target-encoding, source count, sim-weighted kNN label (all / same source), max sim, top-1 label.
Stackers: LogReg and small RandomForest on those ~9 features. FINAL (declared a priori) = mean of the two.
Only SMILES / strain / Culture used. CC50 / IC50 never touched.

CV: random stratified 5-fold x 3 seeds (matches test-vs-train similarity per 002) AND scaffold-grouped for reference.
Run: .venv/bin/python experiments/003_knn_in_source_stack/run.py | tee experiments/003_knn_in_source_stack/stdout.txt
"""
import sys, importlib.util, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, brier_score_loss
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]; OUT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("e001", ROOT / "experiments/001_baseline_source_lr_rf/run.py")
e1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e1)       # read-only reuse of 001 helpers
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

SEEDS = [42, 7, 2024]; SENT = e1.SENT; M_SMOOTH = 2.0
tr, te, y, s = e1.load()
groups = np.array([e1.scaffold_of(x) for x in tr.SMILES])
key = lambda d: (d.strain.str.lower().str.strip() + " | " + d.Culture.str.lower().str.strip()).values
src_tr, src_te = key(tr), key(te)
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
ftr = [gen.GetFingerprint(Chem.MolFromSmiles(x)) for x in tr.SMILES]
fte = [gen.GetFingerprint(Chem.MolFromSmiles(x)) for x in te.SMILES]
SIM_tr = np.array([DataStructs.BulkTanimotoSimilarity(f, ftr) for f in ftr])   # 320 x 320
SIM_te = np.array([DataStructs.BulkTanimotoSimilarity(f, ftr) for f in fte])   # 597 x 320
base = np.mean((y - y.mean()) ** 2); C_all = y[s == 0].mean(); mask = y != y.max()
FEATS = ["te_logit", "log_n_src", "knn_all", "maxsim_all", "top1_all", "knn_src", "maxsim_src", "top1_src", "top1_src_x_sim"]


def feats(S, q_src, ref_idx, self_of=None):
    """S: (nq, ntrain) similarities of query rows to ALL train rows; use only ref_idx columns.
    self_of: for LOO, self_of[i] = train index of query i (excluded from its own reference)."""
    lab = s[ref_idx].astype(float); rs = src_tr[ref_idx]; prior = lab.mean(); out = []
    for i in range(len(S)):
        sim = S[i, ref_idx].copy()
        valid = np.ones(len(ref_idx), bool)
        if self_of is not None: valid &= ref_idx != self_of[i]
        same = valid & (rs == q_src[i]); n_src = same.sum()
        te_ = (lab[same].sum() + M_SMOOTH * prior) / (n_src + M_SMOOTH)
        v = np.where(valid)[0]; top = v[np.argsort(-sim[v])[:5]]; w = sim[top] ** 3 + 1e-6
        knn_all = (w * lab[top]).sum() / w.sum()
        sv = np.where(same)[0]
        if len(sv):
            ts = sv[np.argsort(-sim[sv])[:3]]; ws = sim[ts] ** 3 + 1e-6
            knn_src = (ws * lab[ts]).sum() / ws.sum(); ms = sim[ts[0]]; t1s = lab[ts[0]]
        else: knn_src, ms, t1s = te_, 0.0, te_
        out.append([np.log(te_ / (1 - te_)), np.log1p(n_src), knn_all, sim[top[0]], lab[top[0]], knn_src, ms, t1s, t1s * ms])
    return pd.DataFrame(out, columns=FEATS)


def stackers(seed):
    return {"LR": make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)),
            "RF": RandomForestClassifier(300, min_samples_leaf=3, max_features=0.6, random_state=seed, n_jobs=4)}


def cv_eval(split_fn):
    P = {k: np.zeros(len(y)) for k in ("LR", "RF")}
    for sd in SEEDS:
        for ti, vi in split_fn(sd):
            Ftr = feats(SIM_tr[ti], src_tr[ti], ti, self_of=ti)          # LOO features on the train fold
            Fva = feats(SIM_tr[vi], src_tr[vi], ti)                      # val rows see only the train fold
            for k, m in stackers(sd).items():
                P[k][vi] += m.fit(Ftr, s[ti]).predict_proba(Fva)[:, 1] / len(SEEDS)
    P["AVG (final)"] = (P["LR"] + P["RF"]) / 2
    return P


def row(name, p):
    pred = p * SENT + (1 - p) * C_all
    return dict(scheme="", model=name, AUC=roc_auc_score(s, p), Brier=brier_score_loss(s, p),
                MSE=np.mean((y - pred) ** 2), MSE_no_outlier=np.mean(((y - pred) ** 2)[mask]),
                x_vs_const=base / np.mean((y - pred) ** 2))


rows = []
schemes = {"random stratified": lambda sd: StratifiedKFold(5, shuffle=True, random_state=sd).split(np.zeros(len(y)), s),
           "scaffold-grouped": lambda sd: StratifiedGroupKFold(5, shuffle=True, random_state=sd).split(np.zeros(len(y)), s, groups)}
oof_random = None
for sname, fn in schemes.items():
    P = cv_eval(fn)
    if sname == "random stratified": oof_random = P
    for k, p in P.items():
        r = row(k, p); r["scheme"] = sname; rows.append(r)
res = pd.DataFrame(rows); res.to_csv(OUT / "cv_results.csv", index=False)
ref = {"random stratified": "001 blend: AUC 0.953  MSE 1.302e7  no-outlier 9.52e6  (1.70x)",
       "scaffold-grouped": "001 blend: AUC 0.880  MSE 1.588e7  no-outlier 1.27e7  (1.39x)"}
pd.set_option("display.width", 200)
for sname in schemes:
    print(f"\n== {sname}   [{ref[sname]}]"); print(res[res.scheme == sname].drop(columns="scheme").round(4).to_string(index=False))

# sharpness: how confident is the final OOF (random CV)?
p = oof_random["AVG (final)"]
print("\nconfidence (random CV, final): mean p | no-IC50 rows = %.3f ; mean p | IC50 rows = %.3f" % (p[s == 1].mean(), p[s == 0].mean()))
print("share of rows with p<0.1 or p>0.9: %.1f%%   (accuracy there: %.1f%%)" % (
    100 * np.mean((p < .1) | (p > .9)), 100 * np.mean(((p > .5) == s)[(p < .1) | (p > .9)])))

# ---- fit on all train -> test
ALL = np.arange(len(y))
Ftr = feats(SIM_tr, src_tr, ALL, self_of=ALL); Fte = feats(SIM_te, src_te, ALL)
pt = np.mean([m.fit(Ftr, s).predict_proba(Fte)[:, 1] for sd in SEEDS for m in stackers(sd).values()], axis=0)
pred = pt * SENT + (1 - pt) * C_all
lut = dict(zip(tr.SMILES.str.strip(), y)); hit = te.SMILES.str.strip().isin(lut)
pred[hit.values] = te.loc[hit, "SMILES"].str.strip().map(lut).values
pd.DataFrame({"index": te["index"], "SI VACV": pred}).to_csv(OUT / "submission_003.csv", index=False)
pd.DataFrame({"index": te["index"], "p_no_ic50": pt}).to_csv(OUT / "test_probabilities.csv", index=False)
print(f"\nwrote submission_003.csv; test mean p={pt.mean():.3f}; rows p>0.9: {(pt>.9).sum()}, p<0.1: {(pt<.1).sum()} of {len(te)}; lookups {hit.sum()}")
old = pd.read_csv(ROOT / "experiments/001_baseline_source_lr_rf/test_probabilities.csv").p_no_ic50.values
print(f"corr with 001 test probabilities: {np.corrcoef(old, pt)[0,1]:.3f}")
