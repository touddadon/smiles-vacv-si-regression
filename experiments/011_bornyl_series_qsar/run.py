"""011 – Second chemotype series: N-(bornan-2-yl) benzamides  (derives from 010; same method, same inputs policy).

Inputs: SMILES + train labels only (no names / sources / restricted columns / LB constants). SI==10000 placeholders excluded from fitting.
DECISION RULE FIXED BEFORE RUNNING: replace the 010 prediction for a bornyl-amide test molecule only if leave-one-out (refit without the
held-out row) of the model on the real-SI aroyl members beats the constant c0 by >= 20% in raw-SI MSE; prefer ridge QSAR if it passes,
else the shrunk class mean if it passes, else leave 010 unchanged.
Run: .venv/bin/python experiments/011_bornyl_series_qsar/run.py | tee experiments/011_bornyl_series_qsar/stdout.txt
"""
from pathlib import Path
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from sklearn.linear_model import Ridge
RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[2]; OUT = Path(__file__).resolve().parent
tr = pd.read_csv(ROOT / "data/train.csv").rename(columns={"SI VACV": "SI"}); te = pd.read_csv(ROOT / "data/test.csv")
BORN = Chem.MolFromSmarts("CC1(C)C2CCC1(C)C(N[CX3](=O)[#6])C2")            # bornan-2-yl amide
AROYL = Chem.MolFromSmarts("[a;r6]-[CX3](=O)[NX3H][CX4]")
SUBST = {"F": (.14, .34, .06), "Cl": (.71, .37, .23), "Br": (.86, .39, .23), "I": (1.12, .35, .18), "CF3": (.88, .43, .54),
         "NO2": (-.28, .71, .78), "CH3": (.56, -.07, -.17), "OCH3": (-.02, .12, -.27), "NH2": (-1.23, -.16, -.66), "NMe2": (.18, -.16, -.83), "OH": (-.67, .12, -.37)}  # Hansch pi, sigma_m, sigma_p
def subst_key(m, a):
    s = a.GetSymbol(); nb = list(a.GetNeighbors())
    if s in ("F", "Cl", "Br", "I"): return s
    if s == "N": return "NO2" if sum(n.GetSymbol() == "O" for n in nb) == 2 else ("NMe2" if sum(n.GetSymbol() == "C" and not n.GetIsAromatic() for n in nb) == 2 else "NH2")
    if s == "O":
        c = [n for n in nb if not n.GetIsAromatic()]
        return "OH" if not c else ("OCH3" if len(c[0].GetNeighbors()) == 1 else "OCH3")      # (only methoxy-like occurs in this series)
    if s == "C":
        if sum(n.GetSymbol() == "F" for n in nb) == 3: return "CF3"
        if len(nb) == 1: return "CH3"
    return None
def describe(smi):
    m = Chem.MolFromSmiles(smi)
    if not m.HasSubstructMatch(BORN): return "not_series", None
    hit = m.GetSubstructMatch(AROYL)
    if not hit: return "non_aroyl", None
    a0 = hit[0]; ring = min((r for r in m.GetRingInfo().AtomRings() if a0 in r), key=len)
    pos = {i: min(abs(ring.index(i) - ring.index(a0)), len(ring) - abs(ring.index(i) - ring.index(a0))) for i in ring}
    pi = sig = 0.0; n_ortho = ring_n = 0
    for i in ring:
        at = m.GetAtomWithIdx(i)
        if at.GetSymbol() == "N": ring_n = 1; n_ortho += int(pos[i] == 1); continue
        for nb in at.GetNeighbors():
            if nb.GetIdx() in ring or nb.GetIdx() == hit[1]: continue
            k = subst_key(m, nb)
            if k is None: continue
            p, sm, sp = SUBST[k]; d = pos[i]; pi += p; sig += sm if d == 2 else sp; n_ortho += int(d == 1)
    return "aroyl", dict(pi_sum=pi, sigma_sum=sig, n_ortho=n_ortho, ring_N=ring_n)
for d in (tr, te):
    r = d.SMILES.map(describe); d["kind"] = [k for k, _ in r]; d["feat"] = [f for _, f in r]
real = tr[tr.SI != 10000].copy()
print("kinds train(real SI) / train(10000 placeholder) / test:", dict(real.kind.value_counts()), "/", dict(tr[tr.SI == 10000].kind.value_counts()), "/", dict(te.kind.value_counts()))
ar = real[real.kind == "aroyl"]; print("\nreal-SI aroyl members:"); print(pd.concat([ar[["Title", "SI"]], pd.DataFrame(list(ar.feat), index=ar.index)], axis=1).sort_values("SI", ascending=False).round(2).to_string(index=False))
FE = ["pi_sum", "sigma_sum", "ring_N"]; ALPHA = 1.0; K = 2.0
mat = lambda d: pd.DataFrame(list(d.feat), index=d.index)[FE]
def fit(df):
    X = mat(df); mu, sd = X.mean(), X.std().replace(0, 1); lo, hi = X.min(), X.max(); lg = np.log10(df.SI.clip(lower=0.5))
    m = Ridge(alpha=ALPHA).fit((X - mu) / sd, lg); sm = np.mean(10 ** (lg - m.predict((X - mu) / sd)))
    return lambda d: 10 ** m.predict((mat(d).clip(lo, hi, axis=1) - mu) / sd) * sm
c0_of = lambda R: R[R.kind == "not_series"].SI.mean()
y = ar.SI.values; q, c, k = [], [], []
for i in ar.index:
    R = real.drop(index=i); S = R[R.kind == "aroyl"]; c0 = c0_of(R)
    q.append(float(fit(S)(ar.loc[[i]])[0])); c.append(c0); k.append((S.SI.sum() + K * c0) / (len(S) + K))
mse = lambda p: np.mean((y - np.asarray(p)) ** 2)
print(f"\nLOO on {len(ar)} real-SI aroyl bornyl amides, raw-SI MSE: constant {mse(c):.3e} | shrunk class mean {mse(k):.3e} ({mse(k)/mse(c):.2f}x) | ridge QSAR {mse(q):.3e} ({mse(q)/mse(c):.2f}x)")
print("LOO predictions vs truth (QSAR / class-mean):", [(round(a), round(b), round(t)) for a, b, t in zip(q, k, y)])
choice = "ridge" if mse(q) <= 0.8 * mse(c) else ("classmean" if mse(k) <= 0.8 * mse(c) else "none")
print("pre-declared decision rule (>=20% gain) ->", choice)
p10 = pd.read_csv(ROOT / "experiments/010_series_qsar_clean/submission_010.csv"); pred = p10["SI VACV"].values.copy()
mk = (te.kind == "aroyl").values
if choice != "none":
    f = fit(ar); c0 = c0_of(real)
    pred[mk] = f(te[mk]) if choice == "ridge" else (ar.SI.sum() + K * c0) / (len(ar) + K)
    print("test aroyl bornyl predictions:", np.round(pred[mk]).astype(int).tolist())
pd.DataFrame({"index": te["index"], "SI VACV": pred}).to_csv(OUT / "submission_011.csv", index=False)
print("rows changed vs 010: %d ; mean prediction %.1f" % ((np.abs(pred - p10["SI VACV"].values) > 1e-9).sum(), pred.mean()))
