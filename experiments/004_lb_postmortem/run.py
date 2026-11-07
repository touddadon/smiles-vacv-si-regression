"""004 – Postmortem: 003 scored 1.58e7 on LB (worse than 001's 1.08e7) although CV said it was better. Where do they differ on test?
Uses only SMILES/strain/Culture and our own predictions (no test labels, no restricted columns).
Run: .venv/bin/python experiments/004_lb_postmortem/run.py | tee experiments/004_lb_postmortem/stdout.txt
"""
import numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
tr = pd.read_csv(ROOT / "data/train.csv"); te = pd.read_csv(ROOT / "data/test.csv")
key = lambda d: (d.strain.str.lower().str.strip() + " | " + d.Culture.str.lower().str.strip())
tr["src"], te["src"] = key(tr), key(te); tr["s"] = (tr["SI VACV"] == 10000).astype(int)
p1 = pd.read_csv(ROOT / "experiments/001_baseline_source_lr_rf/test_probabilities.csv").p_no_ic50.values
p3 = pd.read_csv(ROOT / "experiments/003_knn_in_source_stack/test_probabilities.csv").p_no_ic50.values
te["p1"], te["p3"] = p1, p3; te["d"] = p3 - p1
trg = tr.groupby("src").s.agg(["mean", "size"]).rename(columns={"mean": "train_rate", "size": "train_n"})
te = te.join(trg, on="src")
SENT = 1e4
print(f"test mean p: 001 {p1.mean():.3f} | 003 {p3.mean():.3f}   rows p>0.9: 001 {(p1>.9).sum()} | 003 {(p3>.9).sum()}   p<0.1: 001 {(p1<.1).sum()} | 003 {(p3<.1).sum()}")
# expected MSE contribution of confidence: sum over rows of 1e8*p^2 is the price paid if ALL of those rows turn out to have an IC50
print(f"rows where |p3-p1|>0.3: {(te.d.abs()>.3).sum()}  (003 higher: {(te.d>.3).sum()}, lower: {(te.d<-.3).sum()})")
g = te.groupby("src").agg(n=("p3", "size"), train_n=("train_n", "first"), train_rate=("train_rate", "first"),
                          p001=("p1", "mean"), p003=("p3", "mean"), n_conf_hi_003=("p3", lambda x: (x > .9).sum()),
                          n_conf_hi_001=("p1", lambda x: (x > .9).sum()))
g["src"] = [i[:62] for i in g.index]; g = g.set_index("src")
print("\ntest sources, by number of rows where 003 is >0.9 confident (the expensive ones if wrong):")
print(g.sort_values("n_conf_hi_003", ascending=False).head(10).round(2).to_string())
print("\nsources absent/rare in train (train_n<5) and their test rows:", int((te.train_n.fillna(0) < 5).sum()))
# how much of 003's confident mass sits on sources with few train rows or mixed train rate
hi = te[te.p3 > .9]
print(f"003 confident (>0.9) rows: {len(hi)}; of which source has train_n<8: {(hi.train_n.fillna(0)<8).sum()}; train_rate<0.9: {(hi.train_rate.fillna(0)<.9).sum()}")
# calibration view on train (random-CV OOF is in 003) — compare predicted share >0.9 on test vs train
print("\nrows with 0.3<p3<0.7 (hedged):", int(((te.p3 > .3) & (te.p3 < .7)).sum()), "| 001:", int(((te.p1 > .3) & (te.p1 < .7)).sum()))
print("\nlargest disagreements (003 >> 001):")
print(te.sort_values("d", ascending=False).head(8)[["Title", "p1", "p3", "train_n", "train_rate", "src"]].assign(src=lambda x: x.src.str[:55]).round(2).to_string(index=False))
print("\nlargest disagreements (003 << 001):")
print(te.sort_values("d").head(8)[["Title", "p1", "p3", "train_n", "train_rate", "src"]].assign(src=lambda x: x.src.str[:55]).round(2).to_string(index=False))

# ---- self-consistency: expected MSE if the model's probabilities were calibrated on test, vs the LB score actually obtained
C = 285.7
def own_expected_mse(p):   # E over y~{1e4 w.p. p, ~C w.p. 1-p} of (y - pred)^2, pred = p*1e4+(1-p)*C ; ignores spread of non-sentinel SI
    return float(np.mean(p * (1 - p)) * (1e4 - C) ** 2)
for name, p, lb in [("001", p1, 10_803_209.35), ("003", p3, 15_793_206.86)]:
    e = own_expected_mse(p)
    print(f"{name}: expected MSE under own beliefs = {e:.3e} | LB = {lb:.3e} | LB / expected = {lb/e:.2f}")
# constant-prediction reference with the train prior (25%): what you pay with zero information
pi = 0.253; c = pi * 1e4 + (1 - pi) * C
print(f"reference: constant prediction at train prior (pred={c:.0f}) has expected MSE = {pi*(1e4-c)**2 + (1-pi)*(C-c)**2:.3e} if test prior = train prior (outlier-free)")
