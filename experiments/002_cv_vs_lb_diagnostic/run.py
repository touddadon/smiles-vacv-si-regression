"""002 – Why is LB (1.08e7) so far from top teams (~8e5)?  Diagnostic only, no new submission.

Checks (SMILES/strain/Culture only; CC50/IC50 never touched):
 1. Does the test set share scaffolds / near neighbours with train?  (is scaffold-grouped CV too pessimistic?)
 2. Final-blend OOF under three CV schemes: scaffold-grouped (001), random stratified, and the effect of the SI=36067 outlier.
 3. What classifier skill does an MSE like 8e5 imply?  (closed form, assumed prior 25%)

Run: .venv/bin/python experiments/002_cv_vs_lb_diagnostic/run.py | tee experiments/002_cv_vs_lb_diagnostic/stdout.txt
"""
import sys, importlib.util, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("e001", ROOT / "experiments/001_baseline_source_lr_rf/run.py")
e1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e1)      # read-only reuse of 001 helpers
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

tr, te, y, s = e1.load()
gtr = np.array([e1.scaffold_of(x) for x in tr.SMILES]); gte = np.array([e1.scaffold_of(x) for x in te.SMILES])
Xtr, Xte = e1.build_features(tr, te)
SENT = e1.SENT; base = np.mean((y - y.mean()) ** 2)

# ---- 1. test vs train overlap
sc_tr = set(gtr)
print(f"[1] test rows whose Murcko scaffold also occurs in train: {np.mean([g in sc_tr for g in gte]):.1%}")
print(f"    train rows whose scaffold occurs in another train row : {pd.Series(gtr).duplicated(keep=False).mean():.1%}")
g = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
ftr = [g.GetFingerprint(Chem.MolFromSmiles(x)) for x in tr.SMILES]; fte = [g.GetFingerprint(Chem.MolFromSmiles(x)) for x in te.SMILES]
nn_te = np.array([max(DataStructs.BulkTanimotoSimilarity(f, ftr)) for f in fte])
def nn_cv(groups):   # NN similarity to train rows of OTHER scaffolds (what grouped CV sees)
    return np.array([max(sim for sim, gg in zip(DataStructs.BulkTanimotoSimilarity(ftr[i], ftr), groups) if gg != groups[i])
                     for i in range(len(ftr))])
nn_g = nn_cv(gtr)
print(f"    NN Tanimoto to train: test median {np.median(nn_te):.2f} | grouped-CV validation rows median {np.median(nn_g):.2f}"
      f"  (share >=0.7: test {np.mean(nn_te>=.7):.0%} vs grouped-CV {np.mean(nn_g>=.7):.0%})")

# ---- 2. final blend under different CV schemes
cols = e1.feature_sets(Xtr.columns)["structure + meta"]; S_tr, _ = e1.source_onehot(tr, te)
Xn = e1.to_numeric(Xtr[cols])
def run(split_fn, seeds=(42, 7, 2024)):
    P = np.zeros((2, len(y)))
    for sd in seeds:
        for ti, vi in split_fn(sd):
            P[0, vi] += LogisticRegression(C=1.0, max_iter=2000).fit(S_tr.iloc[ti], s[ti]).predict_proba(S_tr.iloc[vi])[:, 1] / len(seeds)
            P[1, vi] += e1.make_rf(sd).fit(Xn[ti], s[ti]).predict_proba(Xn[vi])[:, 1] / len(seeds)
    return P
schemes = {
 "scaffold-grouped (001)": lambda sd: StratifiedGroupKFold(5, shuffle=True, random_state=sd).split(Xn, s, gtr),
 "random stratified":      lambda sd: StratifiedKFold(5, shuffle=True, random_state=sd).split(Xn, s),
}
C = y[s == 0].mean(); mask = y != y.max()           # y.max() is the SI=36067 outlier
print("\n[2] OOF of source-LR / RF / blend under different CV schemes")
print(f"    {'scheme':26s}{'model':8s}{'AUC':>7s}{'MSE':>12s}{'MSE w/o outlier':>17s}")
for name, fn in schemes.items():
    P = run(fn)
    for lab, p in zip(["srcLR", "RF", "blend"], [P[0], P[1], .5 * P[0] + .5 * P[1]]):
        pred = p * SENT + (1 - p) * C
        print(f"    {name:26s}{lab:8s}{roc_auc_score(s, p):7.3f}{np.mean((y-pred)**2):12.3e}{np.mean(((y-pred)**2)[mask]):17.3e}")
print(f"    constant-mean baseline: {base:.3e}  (without outlier row: {np.mean(((y-y.mean())**2)[mask]):.3e})")
print(f"    oracle classifier + const C: {np.mean((y-np.where(s==1,SENT,C))**2):.3e}  "
      f"(without outlier: {np.mean(((y-np.where(s==1,SENT,C))**2)[mask]):.3e})  <- outlier row alone = {(y.max()-C)**2/len(y):.3e}")

# ---- 3. skill implied by an MSE, assuming prior pi and symmetric calibrated errors
pi = s.mean()
print(f"\n[3] MSE implied by a classifier giving p=a to no-IC50 rows and p=b to the rest (prior {pi:.0%}, outlier-free):")
print("    MSE ~= pi*(1-a)^2*1e8 + (1-pi)*b^2*1e8")
for a, b in [(0.5, .17), (0.7, .1), (0.8, .08), (0.9, .05), (0.95, .03), (0.98, .01)]:
    print(f"    a={a:.2f} b={b:.2f} -> {pi*(1-a)**2*1e8+(1-pi)*b**2*1e8:10.3e}")
print("    LB 1.08e7 (us) ~ a=0.5,b=0.17 ;  LB 8.1e5 (rank 2) ~ a=0.9,b=0.05 i.e. AUC well above 0.95")
