"""023 – Is REPRESENTATION the bottleneck?  The free classical test, before spending 2.6 GB on embeddings.
Derives from 018 (the Poisson base, LB 1,621,044) and 022 (which closed the last idea working on current data).

THE QUESTION.  020 established that only correlation is left to raise (rho = 0.60; at the optimal scale
MSE ~ Var(t)(1-rho^2), so rho 0.60 -> 1.29e6, 0.70 -> 1.03e6).  Pretrained embeddings (ChemBERTa/MolFormer) are a
candidate, but they cost ~2.6 GB of downloads and this venv is Python 3.14 (torch wheels may not exist).  There is a
free test of the SAME hypothesis: if representation is the bottleneck, then enriching the CLASSICAL representation
should show something.  A null result here is strong evidence a learned embedding will not help either; a positive
makes the embedding a much better bet and tells us what we are buying.

Our current features (F0) are binary ECFP4(2048) + MACCS(167) + RDKit descList(~210).  Things F0 throws away:
  * substructure MULTIPLICITY - binary bits lose how many times a fragment occurs (-> Morgan counts)
  * topological distance relationships - circular fingerprints only see local environments
    (-> atom pairs, topological torsions, RDKit path fingerprint, Avalon)
  * whole-molecule property autocorrelation and eigenvalue-based shape/charge summaries
    (-> AUTOCORR2D, BCUT2D, MQN)
All available in the installed RDKit, no download.

FEATURE SETS (declared a priori):
  F0  base                = current representation (reference; must reproduce 018's 1.711)
  F1  + Morgan counts     = F0 + count-based Morgan(2048)
  F2  + other families    = F0 + AtomPair(2048) + TopologicalTorsion(2048) + RDKitFP(2048) + Avalon(1024)
  F3  + extra descriptors = F0 + AUTOCORR2D + BCUT2D + MQN
  F4  everything          = F0 + F1 + F2 + F3 additions
Model and CV are held FIXED so the comparison is about representation only: LightGBM Poisson with the exact
hyperparameters of 017/018 (no retuning - retuning per feature set would confound the ablation), folds over v2's
320 rows, external pool added to training and dropped on shared InChIKey skeleton, weights 1.0/1.0/0.5,
5-fold x 3 seeds, source-grouped (HEADLINE, comparable to 018's 1.711) and skeleton-grouped.

A-PRIORI GATE: a set must beat F0 by >= 5% on the source-grouped outlier-excluded headline AND not lose more than
2% on skeleton-grouped.  PLUS the diagnostic that has now fired three times (003, 021, 022): **any set that gains
on skeleton-grouped while losing on source-grouped is rejected regardless of its numbers** - that divergence means
the features encode paper/chemotype identity rather than chemistry.
Inputs: SMILES only.  v2 `SI VACV` + external `si` as targets.  test.csv read with usecols if the gate passes.
Run: .venv/bin/python experiments/023_classical_feature_enrichment/run.py | tee experiments/023_classical_feature_enrichment/stdout.txt
"""
import warnings, pickle, hashlib; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.model_selection import GroupKFold
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator, MACCSkeys, Descriptors, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Chem.inchi import MolToInchiKey
from rdkit.Avalon import pyAvalonTools
RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[2]; OUT = Path(__file__).resolve().parent
CACHE = ROOT / ".cache"; CACHE.mkdir(exist_ok=True)
SEEDS = (42, 7, 2024); NFOLD = 5
GATE_REL, GATE_GUARD = 1.05, 0.98
W_V2, W_STRICT, W_RELAXED = 1.0, 1.0, 0.5
POIS = dict(objective="poisson", n_estimators=400, learning_rate=0.05, num_leaves=15, min_child_samples=10,
            feature_fraction=0.3, bagging_fraction=0.8, bagging_freq=1, verbose=-1, n_jobs=8)

# ---------------------------------------------------------------- pool (identical assembly to 016-022)
v2 = pd.read_csv(ROOT / "data/train_v2.csv").rename(columns={"SI VACV": "SI"})
ext = pd.read_csv(ROOT / "data/vacv-si-dataset/vacv_si_train_ready.csv")
ext = ext[ext.pairing.isin(["strict", "relaxed_cell_line", "inactive"])].copy()
ext = ext.groupby(["inchikey", "doi", "cell_line", "pairing"], dropna=False, as_index=False).agg(
    smiles=("smiles", "first"), si=("si", "median"))
def ikey(s):
    m = Chem.MolFromSmiles(s); return MolToInchiKey(m) if m else None
v2["ik"] = v2.SMILES.map(ikey)
v2["skel"] = v2.ik.map(lambda k: k.split("-")[0] if isinstance(k, str) else None)
ext["skel"] = ext.inchikey.map(lambda k: k.split("-")[0] if isinstance(k, str) else None)
ext = ext[~ext.inchikey.isin(set(v2.ik.dropna()))].reset_index(drop=True)
v2["w"] = W_V2; ext["w"] = np.where(ext.pairing == "relaxed_cell_line", W_RELAXED, W_STRICT)
v2["prov"] = "v2|" + v2.strain.str.lower().str.strip() + "|" + v2.Culture.str.lower().str.strip()
ext = ext.rename(columns={"smiles": "SMILES", "si": "SI"})
cols = ["SMILES", "SI", "skel", "w"]
pool = pd.concat([v2[cols], ext[cols]], ignore_index=True)
NV, NP = len(v2), len(pool)
y = pool.SI.values.astype(float); W = pool.w.values; skel = pool.skel.values
src_id = pd.factorize(v2.prov)[0]
OUTLIER = int(np.argmax(y[:NV]))

# ---------------------------------------------------------------- feature blocks
mg_bit = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
mg_cnt = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
ap_gen = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=2048)
tt_gen = rdFingerprintGenerator.GetTopologicalTorsionGenerator(fpSize=2048)
rk_gen = rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=2048)
def blocks(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None: return None
    out = {}
    out["ecfp"] = np.array(list(mg_bit.GetFingerprint(m)), dtype=np.int8)
    out["maccs"] = np.array(list(MACCSkeys.GenMACCSKeys(m)), dtype=np.int8)
    out["desc"] = np.nan_to_num(np.array([d(m) for _, d in Descriptors._descList], dtype=float), posinf=0, neginf=0).clip(-1e6, 1e6)
    out["ecfp_cnt"] = np.array(mg_cnt.GetCountFingerprintAsNumPy(m), dtype=np.float32)
    out["ap"] = np.array(list(ap_gen.GetFingerprint(m)), dtype=np.int8)
    out["tt"] = np.array(list(tt_gen.GetFingerprint(m)), dtype=np.int8)
    out["rdkfp"] = np.array(list(rk_gen.GetFingerprint(m)), dtype=np.int8)
    out["avalon"] = np.array(list(pyAvalonTools.GetAvalonFP(m, nBits=1024)), dtype=np.int8)
    extra = []
    for fn, n in ((rdMolDescriptors.CalcAUTOCORR2D, 192), (rdMolDescriptors.BCUT2D, 8), (rdMolDescriptors.MQNs_, 42)):
        try: v = np.array(fn(m), dtype=float)
        except Exception: v = np.zeros(n)
        if v.shape[0] != n: v = np.resize(v, n)
        extra.append(np.nan_to_num(v, posinf=0, neginf=0).clip(-1e6, 1e6))
    out["extra"] = np.concatenate(extra)
    return out
def build(smiles, tag):
    cf = CACHE / f"feat023_{tag}_{hashlib.sha1('|'.join(smiles).encode()).hexdigest()[:14]}.pkl"
    if cf.exists(): return pickle.load(open(cf, "rb"))
    print(f"  building blocks for {len(smiles)} molecules ({tag}) ...", flush=True)
    rows = [blocks(s) for s in smiles]
    keys = ["ecfp", "maccs", "desc", "ecfp_cnt", "ap", "tt", "rdkfp", "avalon", "extra"]
    dims = {k: len(next(r[k] for r in rows if r is not None)) for k in keys}
    B = {k: np.zeros((len(smiles), dims[k]), dtype=np.float32) for k in keys}
    ok = np.zeros(len(smiles), bool)
    for i, r in enumerate(rows):
        if r is None: continue
        ok[i] = True
        for k in keys: B[k][i] = r[k]
    pickle.dump((B, ok), open(cf, "wb")); return B, ok
B, OKP = build(list(pool.SMILES), "pool")
print("block dims:", {k: v.shape[1] for k, v in B.items()}, "| unparsed pool rows:", int((~OKP).sum()))
SETS = {
    "F0_base":        ["ecfp", "maccs", "desc"],
    "F1_morgan_cnt":  ["ecfp", "maccs", "desc", "ecfp_cnt"],
    "F2_other_fps":   ["ecfp", "maccs", "desc", "ap", "tt", "rdkfp", "avalon"],
    "F3_extra_desc":  ["ecfp", "maccs", "desc", "extra"],
    "F4_everything":  ["ecfp", "maccs", "desc", "ecfp_cnt", "ap", "tt", "rdkfp", "avalon", "extra"],
}
XS = {n: np.hstack([B[k] for k in ks]) for n, ks in SETS.items()}
print("feature-set widths:", {n: X.shape[1] for n, X in XS.items()})

def train_rows(v2_tr, va):
    bad = set(skel[va]) - {None}
    return np.array(list(v2_tr) + [i for i in range(NV, NP) if skel[i] not in bad], dtype=int)
def splits(kind, sd):
    g = src_id if kind == "source-grouped" else pd.factorize(pd.Series(
        [MurckoScaffold.MurckoScaffoldSmiles(smiles=s) if isinstance(s, str) else "" for s in pool.SMILES[:NV]]))[0]
    gg = pd.factorize(pd.Series(g))[0]
    return GroupKFold(NFOLD).split(np.arange(NV), groups=np.random.RandomState(sd).permutation(gg.max() + 1)[gg])

rows = []
for kind in ("source-grouped", "skeleton-grouped"):
    P = {n: np.zeros(NV) for n in SETS}; C = np.zeros(NV)
    for sd in SEEDS:
        print(f"  [{kind}] seed {sd}", flush=True)
        for a, b in splits(kind, sd):
            v2_tr, va = np.asarray(a), np.asarray(b)
            tr = train_rows(v2_tr, va); cap = float(y[v2_tr].max())
            C[va] += y[v2_tr].mean() / len(SEEDS)
            for n, Xf in XS.items():
                m = lgb.LGBMRegressor(random_state=sd, **POIS).fit(Xf[tr], y[tr], sample_weight=W[tr])
                P[n][va] += np.clip(m.predict(Xf[va]), 0.0, cap) / len(SEEDS)
    keep = np.arange(NV) != OUTLIER
    bb = float(np.mean((y[:NV] - C) ** 2)); bk = float(np.mean((y[:NV][keep] - C[keep]) ** 2))
    for n in SETS:
        e = (y[:NV] - P[n]) ** 2
        rows.append(dict(cv=kind, fset=n, width=XS[n].shape[1], mse=float(e.mean()), ratio=bb / float(e.mean()),
                         mse_no_outlier=float(e[keep].mean()), ratio_no_outlier=bk / float(e[keep].mean()),
                         mean_pred=float(P[n].mean()), sigma_pred=float(P[n].std())))
    pd.DataFrame(rows).to_csv(OUT / "cv_results.csv", index=False)
R = pd.DataFrame(rows)
print("\n=== raw-SI MSE on v2's 320 rows (ratio = const/model; >1 better) ===")
print(R.round(3).to_string(index=False))
H = R.set_index(["cv", "fset"]).ratio_no_outlier
b_s, b_k = H[("source-grouped", "F0_base")], H[("skeleton-grouped", "F0_base")]
print(f"\n=== HEADLINE (source-grouped, outlier-excluded) ===   [018's comparable figure: 1.711]")
best, ok = None, False
for n in SETS:
    s, k = H[("source-grouped", n)], H[("skeleton-grouped", n)]
    div = (k > b_k) and (s < b_s)
    tag = ""
    if n != "F0_base":
        if div: tag = "  REJECTED by the divergence diagnostic (gains on skeleton, loses on source)"
        elif s >= GATE_REL * b_s and k >= GATE_GUARD * b_k: tag = "  PASSES GATE"
    print("  %-16s (%5d feats)  source %.3f | skeleton %.3f%s" % (n, XS[n].shape[1], s, k, tag))
    if n != "F0_base" and not div and s >= GATE_REL * b_s and k >= GATE_GUARD * b_k:
        if best is None or s > H[("source-grouped", best)]: best, ok = n, True
print(f"\nF0 reproduces 018? source {b_s:.3f} vs 1.711 expected")
if ok:
    print(f"\nGATE PASSED -> {best}; building submission_023.csv")
    te = pd.read_csv(ROOT / "data/test.csv", usecols=["index", "SMILES"])
    Bt, okt = build(list(te.SMILES), "test")
    Xtr = XS[best]; Xte = np.hstack([Bt[k] for k in SETS[best]])
    cap = float(y[:NV].max())
    pred = np.mean([np.clip(lgb.LGBMRegressor(random_state=sd, **POIS).fit(Xtr, y, sample_weight=W).predict(Xte), 0.0, cap)
                    for sd in SEEDS], axis=0)
    pred = np.where(okt, pred, y[:NV].mean())
    print("  test: mean %.1f median %.1f max %.1f sigma %.1f ; rows>1000 %d"
          % (pred.mean(), np.median(pred), pred.max(), pred.std(), int((pred > 1000).sum())))
    print("  018 base for comparison (LB 1,621,044): mean 79.9 sigma 336.0 max 2500")
    pd.DataFrame({"index": te["index"], "SI VACV": pred}).to_csv(OUT / "submission_023.csv", index=False)
else:
    print("\nGATE NOT PASSED -> no submission written (as declared a priori).")
    print("Read-across to the embedding question: a null result here is evidence that a learned")
    print("representation will not help either, since it is the same hypothesis at higher cost.")
