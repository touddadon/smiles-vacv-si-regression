"""010 – Clean, chemistry-based replacement of 009 (no leaderboard-derived constants, no hand-made classes).

Model (everything fitted on TRAIN labels only; test uses SMILES only):
  * Series = tricyclo[3.2.2.0(2,4)]nonene-dicarboximide N-acylamino compounds (tecovirimat's core).
  * Within the aroyl-hydrazide members, a ridge QSAR (descriptors clipped to the training range = applicability domain)  log10(SI) ~ pi_sum + sigma_sum + n_ortho + ring_N
    on standard Hansch pi / Hammett sigma substituent constants of the benzoyl ring (interpretable, extrapolates to unseen substituents).
    Back-transformed to the mean with Duan smearing (we are scored on raw MSE).
  * Series members with a different linker (ureas, oxamides, ...) -> shrunk train mean of that sub-class.
  * Every other molecule -> c0 = plain mean SI of the real-SI TRAIN rows outside the series (the MSE-optimal constant under train).
  * Rows with SI == 10000 (IC50 missing) are excluded from fitting (a placeholder, not a measurement; the LB target does not contain it).
No Title/names, no provenance/source strings, no CC50/IC50 columns, no test labels, no LB-probe numbers.
Run: .venv/bin/python experiments/010_series_qsar_clean/run.py | tee experiments/010_series_qsar_clean/stdout.txt
"""
from pathlib import Path
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from sklearn.linear_model import Ridge
RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[2]; OUT = Path(__file__).resolve().parent
tr = pd.read_csv(ROOT / "data/train.csv").rename(columns={"SI VACV": "SI"}); te = pd.read_csv(ROOT / "data/test.csv")
CORE = Chem.MolFromSmarts("[NX3]1C(=O)[CH]2[CH]3[#6]~[#6][CH]([CH]4C[CH]34)[CH]2C1=O")
AROYL = Chem.MolFromSmarts("[a;r5,r6]-[CX3](=O)[NX3H][NX3]([CX3]=O)[CX3]=O")
RIDGE_ALPHA = 1.0; SHRINK_K = 2.0
# Hansch pi, Hammett sigma_meta, sigma_para (standard values, Hansch/Leo/Taft 1991)
SUBST = {"F": (.14, .34, .06), "Cl": (.71, .37, .23), "Br": (.86, .39, .23), "I": (1.12, .35, .18), "CF3": (.88, .43, .54),
         "NO2": (-.28, .71, .78), "CH3": (.56, -.07, -.17), "OCH3": (-.02, .12, -.27), "NH2": (-1.23, -.16, -.66),
         "NMe2": (.18, -.16, -.83), "OH": (-.67, .12, -.37)}
def subst_key(m, atom):
    s = atom.GetSymbol(); nbrs = [n for n in atom.GetNeighbors()]
    if s in ("F", "Cl", "Br", "I"): return s
    if s == "N":
        if sum(1 for n in nbrs if n.GetSymbol() == "O") == 2: return "NO2"
        h = [n for n in nbrs if n.GetSymbol() == "C" and not n.GetIsAromatic()]
        return "NMe2" if len(h) == 2 else "NH2"
    if s == "O":
        c = [n for n in nbrs if not n.GetIsAromatic()]
        if not c: return "OH"
        chain = 1; cur = c[0]; seen = {atom.GetIdx()}
        while True:                                            # count carbons in an alkyl chain
            nxt = [n for n in cur.GetNeighbors() if n.GetSymbol() == "C" and n.GetIdx() not in seen and not n.GetIsAromatic()]
            seen.add(cur.GetIdx())
            if not nxt: break
            chain += 1; cur = nxt[0]
        return ("OR", chain)
    if s == "C":
        if sum(1 for n in nbrs if n.GetSymbol() == "F") == 3: return "CF3"
        if all(n.GetSymbol() in ("H",) or n.GetIdx() == atom.GetIdx() for n in nbrs if not n.GetIsAromatic() and n.GetIdx() not in [x.GetIdx() for x in atom.GetNeighbors() if x.IsInRing()]) and len(nbrs) == 1: return "CH3"
    return None

def describe(smi):
    """-> (kind, features dict)  kind in {not_series, non_aroyl, aroyl5, aroyl6}"""
    m = Chem.MolFromSmiles(smi)
    if not m.HasSubstructMatch(CORE): return "not_series", None
    hit = m.GetSubstructMatch(AROYL)
    if not hit: return "non_aroyl", None
    a0 = hit[0]; ring = min((r for r in m.GetRingInfo().AtomRings() if a0 in r), key=len)
    if len(ring) == 5: return "aroyl5", None
    pos = {i: min(abs(ring.index(i) - ring.index(a0)), len(ring) - abs(ring.index(i) - ring.index(a0))) for i in ring}
    pi = sig = 0.0; n_ortho = ring_n = 0
    for i in ring:
        at = m.GetAtomWithIdx(i)
        if at.GetSymbol() == "N":
            ring_n = 1; n_ortho += int(pos[i] == 1); continue
        for nb in at.GetNeighbors():
            if nb.GetIdx() in ring or nb.GetIdx() == hit[1]: continue
            k = subst_key(m, nb)
            if k is None: continue
            if isinstance(k, tuple): p, sm, sp = (-.02 + .5 * (k[1] - 1), .12, -.27)       # alkoxy: pi grows ~0.5 per CH2
            else: p, sm, sp = SUBST[k]
            d = pos[i]; pi += p; sig += sm if d == 2 else sp; n_ortho += int(d == 1)
    return "aroyl6", dict(pi_sum=pi, sigma_sum=sig, n_ortho=n_ortho, ring_N=ring_n)

for d in (tr, te):
    r = d.SMILES.map(describe); d["kind"] = [k for k, _ in r]; d["feat"] = [f for _, f in r]
real = tr[tr.SI != 10000].copy()                                                   # real measurements only (keeps the SI=36067 row)
print(f"train rows with real SI: {len(real)} (excluded 10000 placeholders: {(tr.SI==10000).sum()}); SI mean {real.SI.mean():.1f}, median {real.SI.median():.1f}, max {real.SI.max():.0f}")
print("kinds  train(real) / test:", dict(real.kind.value_counts()), "/", dict(te.kind.value_counts()))
FE = ["pi_sum", "sigma_sum", "n_ortho", "ring_N"]
mat = lambda d: pd.DataFrame(list(d.feat), index=d.index)[FE]

def fit_ridge(df):
    X = mat(df); mu, sd = X.mean(), X.std().replace(0, 1); lo, hi = X.min(), X.max()
    lg = np.log10(df.SI.clip(lower=0.5))
    m = Ridge(alpha=RIDGE_ALPHA).fit((X - mu) / sd, lg); res = lg - m.predict((X - mu) / sd)
    smear = np.mean(10 ** res)                                                      # Duan smearing -> conditional mean on raw scale
    # applicability domain: descriptors of new molecules are clipped to the range seen in training (no linear extrapolation)
    return lambda d: 10 ** m.predict((mat(d).clip(lo, hi, axis=1) - mu) / sd) * smear, m, mu, sd
c0_of = lambda R: R[R.kind == "not_series"].SI.mean()

# ---------- leave-one-out inside the series (real-SI rows) -- model fitted without the held-out row
ser = real[real.kind == "aroyl6"]; c0 = c0_of(real)
loo_q, loo_c, loo_k = [], [], []
for i in ser.index:
    R = real.drop(index=i); S = R[R.kind == "aroyl6"]
    f, *_ = fit_ridge(S); loo_q.append(float(f(ser.loc[[i]])[0]))
    loo_c.append(c0_of(R))
    sc = ser.loc[i]; cls_key = (ser.loc[i, "feat"]["ring_N"], ser.loc[i, "feat"]["n_ortho"] > 0, ser.loc[i, "feat"]["pi_sum"] > 0.5 and ser.loc[i, "feat"]["sigma_sum"] > 0.1)
    same = S[[(r["ring_N"], r["n_ortho"] > 0, r["pi_sum"] > 0.5 and r["sigma_sum"] > 0.1) == cls_key for r in S.feat]]
    loo_k.append(c0_of(R) if len(same) == 0 else (same.SI.sum() + SHRINK_K * c0_of(R)) / (len(same) + SHRINK_K))
y = ser.SI.values; mse = lambda p: np.mean((y - np.asarray(p)) ** 2)
print(f"\nLOO on {len(ser)} aroyl-hydrazide series rows (raw-SI MSE): constant(c0) {mse(loo_c):.3e} | descriptor-class means {mse(loo_k):.3e} ({mse(loo_k)/mse(loo_c):.2f}x) | "
      f"ridge QSAR {mse(loo_q):.3e} ({mse(loo_q)/mse(loo_c):.2f}x)  corr(log) {np.corrcoef(np.log10(y), np.log10(loo_q))[0,1]:.2f}")
f, m, mu, sd = fit_ridge(ser)
print("ridge QSAR coefficients (standardized features, log10 SI):", dict(zip(FE, m.coef_.round(2))), "| intercept %.2f" % m.intercept_)

# ---------- test predictions
pred = np.full(len(te), c0)
msk = te.kind == "aroyl6"; pred[msk.values] = f(te[msk])
na_tr = real[real.kind == "non_aroyl"].SI; pred[(te.kind == "non_aroyl").values] = (na_tr.sum() + SHRINK_K * c0) / (len(na_tr) + SHRINK_K)
print(f"\nc0 (train mean of real-SI non-series rows) = {c0:.1f}; non-aroyl series sub-class prediction = {pred[(te.kind=='non_aroyl').values][0]:.1f}")
print("aroyl6 test predictions: n=%d  min %.0f  median %.0f  max %.0f ; rows >1000: %d" % (msk.sum(), pred[msk.values].min(), np.median(pred[msk.values]), pred[msk.values].max(), (pred[msk.values] > 1000).sum()))
print("overall test mean prediction %.1f" % pred.mean())
pd.DataFrame({"index": te["index"], "SI VACV": pred}).to_csv(OUT / "submission_010.csv", index=False)
out = te[["index", "kind"]].copy(); out["pred"] = pred; out = pd.concat([out, mat(te[msk]).reindex(out.index)], axis=1); out.to_csv(OUT / "test_predictions_detail.csv", index=False)
p9 = pd.read_csv(ROOT / "experiments/009_tpv_series_classes/submission_009.csv")["SI VACV"].values
print("corr with 009 predictions: %.3f ; rows where |010-009|>500: %d" % (np.corrcoef(pred, p9)[0, 1], (np.abs(pred - p9) > 500).sum()))
