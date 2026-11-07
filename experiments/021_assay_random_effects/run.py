"""021 (backlog A2, generalised) – Parsed assay descriptors with shrunk, scale-neutral offsets on the main model.
Derives from 018 (the Poisson base, LB 1,621,044), 016 Finding 3 (naive pooling of the series broke at 0.53x),
014 (assay offsets are real: corr(logCC,logIC)=0.436 and CC50's source-grouped R2 is -0.098), 020 (global scale
is not estimable).

HYPOTHESIS.  SI = CC50/IC50 is measured under conditions that shift it multiplicatively.  CC50 depends on cell type
(proliferation rate, metabolic competence) and IC50 on VACV strain susceptibility, so the same compound reports a
different SI in Vero than in primary human fibroblasts.  Our main model ignores this entirely.  Modelling it as a
SHRUNK, SCALE-NEUTRAL multiplicative offset per parsed condition should raise correlation on all 597 test rows -
unlike the series-only version of A2, which touches 32 of 597.

WHAT MAKES THIS DIFFERENT FROM 003 (which scored 15,793,207 after topping random CV).  003 used the exact
`strain|Culture` STRING as a source identity - 45 distinct values, effectively a paper ID, i.e. shortcut learning.
Here we use only PARSED, interpretable conditions with a stated reason, never the raw string, never the
co-reported-virus pattern (a "cowpox + ectromelia" mention is a paper signature, not a condition of the VACV
measurement), and never their interaction:
  * cell_line (Vero, HFF, HEL, HeLa, BSC-1, BSC-40, PRK, A549, MT-4, CEM, E6SM, CV-1, BHK-21, LungFib, ...)
    REASON: CC50 is a property of the host cell; SI inherits its scale.
  * vacv_strain (Copenhagen, WR, Tiantan, Lister, IHD, unspecified)
    REASON: IC50 depends on strain susceptibility, incl. F13L/VP37 sequence for the tecovirimat class.
The guard is the CV scheme, not a promise: 005 established that source-grouped CV is what catches this failure, so
the gate below requires the gain to survive holding out whole papers/sources.

OFFSET ESTIMATOR (declared a priori).  On the training rows of each fold, for condition level c:
    R_c   = exp( mean_{i in c, y_i>0} log(y_i / p_i) )        geometric mean observed/predicted - robust, because
                                                              020 showed the arithmetic ratio-of-sums is unstable
    w_c   = n_c / (n_c + M),   M = 20                         credibility shrinkage toward "no effect"
    r_c   = R_c ** w_c                                        (multiplicative shrinkage toward 1)
    then NORMALISE: divide every r_c by the row-count-weighted geometric mean of r, so the offsets redistribute
    without changing the global scale.  020 proved the global scale is not estimable from our data; this isolates
    the batch effect from that question instead of smuggling a scale change in.
A level unseen in training gets r = 1, so the model degrades to the base exactly.

CANDIDATES: base (018's Poisson, structure only) | +cell | +cell+strain | +cell_as_lgb_feature (secondary,
less interpretable, included to show what we give up by insisting on the offset form).
EVALUATION: v2's 320 rows, external pool as training augmentation, skeleton leakage guard, weights 1.0/1.0/0.5 -
all identical to 016-020.  CV 5-fold x 3 seeds: source-grouped (strain|Culture for v2, doi for external) = HEADLINE,
skeleton-grouped, and cellline-grouped (sanity: offsets must vanish, so this should return the base exactly).
Headline metric: source-grouped, SI=36067-excluded raw-MSE ratio vs the in-fold constant.

A-PRIORI GATE: the best offset candidate must beat `base` by >= 5% relative on the source-grouped headline AND on
the skeleton-grouped headline, and must be >= 0.98x base under cellline-grouped.  Per 018's lesson, there is NO
mean-prediction veto; mean and sigma_pred are reported as diagnostics only.
Inputs: SMILES + parsed cell line + parsed VACV strain.  No raw provenance strings, no co-virus flags, no DOI as a
feature (DOI builds folds only).  test.csv read with usecols (restricted CC50/IC50 never read).
Run: .venv/bin/python experiments/021_assay_random_effects/run.py | tee experiments/021_assay_random_effects/stdout.txt
"""
import warnings, pickle, hashlib, re; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.model_selection import GroupKFold, KFold
from rdkit import Chem, RDLogger
from rdkit.Chem.inchi import MolToInchiKey
RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[2]; OUT = Path(__file__).resolve().parent
CACHE = ROOT / ".cache"
SEEDS = (42, 7, 2024); NFOLD = 5; SHRINK_M = 20.0
GATE_REL, GATE_GUARD = 1.05, 0.98
W_V2, W_STRICT, W_RELAXED = 1.0, 1.0, 0.5
LGB = dict(objective="poisson", n_estimators=400, learning_rate=0.05, num_leaves=15, min_child_samples=10,
           feature_fraction=0.3, bagging_fraction=0.8, bagging_freq=1, verbose=-1, n_jobs=8)

# ---------------------------------------------------------------- parsers (interpretable conditions only)
CELL_RULES = [                      # ordered: longest / most specific first ('hela' before 'hel', 'helf' before 'hel')
    ("hela", "HeLa"), ("helf", "LungFib"), ("human foreskin fibroblast", "HFF"), ("hff", "HFF"),
    ("lung fibroblast", "LungFib"), ("lung", "LungFib"),
    ("bsc-40", "BSC-40"), ("bsc40", "BSC-40"), ("bsc-1", "BSC-1"), ("bsc1", "BSC-1"),
    ("vero", "Vero"), ("hel", "HEL"), ("prk", "PRK"), ("a549", "A549"), ("mt-4", "MT-4"), ("mt4", "MT-4"),
    ("cem", "CEM"), ("e6sm", "E6SM"), ("cv-1", "CV-1"), ("cv1", "CV-1"), ("bhk-21", "BHK-21"), ("bhk21", "BHK-21"),
    ("bgm", "BGM"), ("mdck", "MDCK"), ("mdbk", "MDBK"), ("l929", "L929"),
]
STRAIN_RULES = [("copenhagen", "Copenhagen"), ("western reserve", "WR"), ("tiantan", "Tiantan"),
                ("lister", "Lister"), ("ihd", "IHD"), ("elstree", "Elstree"), ("ankara", "MVA"), ("mva", "MVA")]
def parse_cell(*fields):
    for f in fields:
        if not isinstance(f, str): continue
        s = re.sub(r"[^a-z0-9\- ]", " ", f.lower())
        for pat, lab in CELL_RULES:
            if pat in s: return lab
    return "unknown"
def parse_strain(*fields):
    for f in fields:
        if not isinstance(f, str): continue
        s = f.lower()
        for pat, lab in STRAIN_RULES:
            if re.search(r"\b" + re.escape(pat), s): return lab
    return "unspecified"

# ---------------------------------------------------------------- pool (identical assembly to 016-020)
v2 = pd.read_csv(ROOT / "data/train_v2.csv").rename(columns={"SI VACV": "SI"})
ext = pd.read_csv(ROOT / "data/vacv-si-dataset/vacv_si_train_ready.csv")
ext = ext[ext.pairing.isin(["strict", "relaxed_cell_line", "inactive"])].copy()
ext = ext.groupby(["inchikey", "doi", "cell_line", "pairing"], dropna=False, as_index=False).agg(
    smiles=("smiles", "first"), si=("si", "median"), strain=("strain", "first"))
def ikey(s):
    m = Chem.MolFromSmiles(s); return MolToInchiKey(m) if m else None
v2["ik"] = v2.SMILES.map(ikey)
v2["skel"] = v2.ik.map(lambda k: k.split("-")[0] if isinstance(k, str) else None)
ext["skel"] = ext.inchikey.map(lambda k: k.split("-")[0] if isinstance(k, str) else None)
ext = ext[~ext.inchikey.isin(set(v2.ik.dropna()))].reset_index(drop=True)
v2["w"] = W_V2; ext["w"] = np.where(ext.pairing == "relaxed_cell_line", W_RELAXED, W_STRICT)
v2["cell"] = [parse_cell(c, s) for c, s in zip(v2.Culture, v2.strain)]
v2["vstrain"] = [parse_strain(s) for s in v2.strain]
ext["cell"] = [parse_cell(c) for c in ext.cell_line]
ext["vstrain"] = [parse_strain(s) for s in ext.strain]
v2["prov"] = "v2|" + v2.strain.str.lower().str.strip() + "|" + v2.Culture.str.lower().str.strip()
ext["prov"] = np.where(ext.doi.notna(), "doi|" + ext.doi.astype(str), "cl|" + ext.cell_line.astype(str))
ext = ext.rename(columns={"smiles": "SMILES", "si": "SI"})
cols = ["SMILES", "SI", "skel", "w", "prov", "cell", "vstrain"]
pool = pd.concat([v2[cols].assign(src="v2"), ext[cols].assign(src="ext")], ignore_index=True)
NV, NP = len(v2), len(pool)
y = pool.SI.values.astype(float); W = pool.w.values; is_v2 = (pool.src == "v2").values
cell = pool.cell.values; vstr = pool.vstrain.values
print(f"pool {NP} ({NV} v2 + {NP-NV} ext)")
print("parsed cell lines:", dict(pool.cell.value_counts().head(12)))
print("parsed VACV strain:", dict(pool.vstrain.value_counts()))
print("v2 'unknown' cell:", int((v2.cell == 'unknown').sum()), "/", NV)
X, S, scaf = pickle.load(open(CACHE / f"feat_016_{hashlib.sha1('|'.join(pool.SMILES).encode()).hexdigest()[:16]}.pkl", "rb"))
skel_f = pool.skel.where(pool.skel.notna(), pd.Series([f"na_{i}" for i in range(NP)], index=pool.index))
skel_id = pd.factorize(skel_f)[0]; prov_id = pd.factorize(pool.prov)[0]; cell_id = pd.factorize(pool.cell)[0]
OUTLIER = int(np.argmax(y[:NV]))

def offsets(tr_i, p_tr, key):
    """shrunk, scale-neutral multiplicative offset per level of `key` (array over pool rows)."""
    yy, pp, kk = y[tr_i], p_tr, key[tr_i]
    ok = (yy > 0) & (pp > 1e-9)
    r, n = {}, {}
    for lev in np.unique(kk[ok]):
        m = ok & (kk == lev)
        if m.sum() == 0: continue
        R = float(np.exp(np.mean(np.log(yy[m] / pp[m])))); w = m.sum() / (m.sum() + SHRINK_M)
        r[lev] = R ** w; n[lev] = int(m.sum())
    if not r: return {}
    tot = sum(n.values()); gm = np.exp(sum(n[l] * np.log(max(r[l], 1e-9)) for l in r) / max(tot, 1))
    return {l: r[l] / gm for l in r}                           # scale-neutral
def apply_off(p, key, rows, r):
    return p * np.array([r.get(key[i], 1.0) for i in rows])

def splits(kind, sd):
    g = {"skeleton-grouped": skel_id, "source-grouped": prov_id, "cellline-grouped": cell_id}[kind]
    gg = pd.factorize(pd.Series(g))[0]; perm = np.random.RandomState(sd).permutation(gg.max() + 1)
    return GroupKFold(min(NFOLD, gg.max() + 1)).split(np.arange(NP), groups=perm[gg])

CANDS = ["base", "+cell", "+cell+strain", "+cell_lgb_feature"]
rows = []
for kind in ("skeleton-grouped", "source-grouped", "cellline-grouped"):
    P = {c: np.zeros(NV) for c in CANDS}; C = np.zeros(NV); seen = np.zeros(NV)
    for sd in SEEDS:
        print(f"  [{kind}] seed {sd}", flush=True)
        for tr_i, va_i in splits(kind, sd):
            tr_i, va_i = np.asarray(tr_i), np.asarray(va_i)
            v2v = va_i[is_v2[va_i]]
            if len(v2v) == 0: continue
            cap = float(y[tr_i].max())
            m = lgb.LGBMRegressor(random_state=sd, **LGB).fit(X[tr_i], y[tr_i], sample_weight=W[tr_i])
            p_va = np.clip(m.predict(X[v2v]), 0.0, cap)
            # inner OOF on the training rows -> residual ratios for the offsets (never uses validation rows)
            inner = np.zeros(len(tr_i))
            for ia, ib in KFold(NFOLD, shuffle=True, random_state=sd).split(tr_i):
                mi = lgb.LGBMRegressor(random_state=sd, **LGB).fit(X[tr_i[ia]], y[tr_i[ia]], sample_weight=W[tr_i[ia]])
                inner[ib] = np.clip(mi.predict(X[tr_i[ib]]), 0.0, cap)
            r_cell = offsets(tr_i, inner, cell); r_str = offsets(tr_i, inner, vstr)
            loc = np.searchsorted(np.arange(NV), v2v)
            P["base"][loc] += p_va / len(SEEDS)
            P["+cell"][loc] += apply_off(p_va, cell, v2v, r_cell) / len(SEEDS)
            P["+cell+strain"][loc] += apply_off(apply_off(p_va, cell, v2v, r_cell), vstr, v2v, r_str) / len(SEEDS)
            # secondary: cell line straight into LightGBM as a categorical column
            Xc = np.hstack([X, cell_id.reshape(-1, 1).astype(np.float32)])
            m2 = lgb.LGBMRegressor(random_state=sd, **LGB).fit(Xc[tr_i], y[tr_i], sample_weight=W[tr_i],
                                                               categorical_feature=[Xc.shape[1] - 1])
            P["+cell_lgb_feature"][loc] += np.clip(m2.predict(Xc[v2v]), 0.0, cap) / len(SEEDS)
            C[loc] += y[tr_i].mean() / len(SEEDS); seen[loc] += 1
    use = seen > 0; keep = use & (np.arange(NV) != OUTLIER)
    b = float(np.mean((y[:NV][use] - C[use]) ** 2)); bk = float(np.mean((y[:NV][keep] - C[keep]) ** 2))
    for c in CANDS:
        e = (y[:NV] - P[c]) ** 2
        rows.append(dict(cv=kind, model=c, mse=float(e[use].mean()), ratio=b / float(e[use].mean()),
                         mse_no_outlier=float(e[keep].mean()), ratio_no_outlier=bk / float(e[keep].mean()),
                         mean_pred=float(P[c][use].mean()), sigma_pred=float(P[c][use].std())))
    pd.DataFrame(rows).to_csv(OUT / "cv_results.csv", index=False)
R = pd.DataFrame(rows)
print("\n=== raw-SI MSE on v2 rows (ratio = const/model; >1 better) ===")
print(R.round(3).to_string(index=False))
H = R.set_index(["cv", "model"]).ratio_no_outlier
print("\n=== HEADLINE, outlier-excluded, by scheme ===")
for c in CANDS:
    print("  %-20s source %.3f | skeleton %.3f | cellline %.3f" % (c, H[("source-grouped", c)], H[("skeleton-grouped", c)], H[("cellline-grouped", c)]))
# a-priori gate
base_s, base_k, base_c = H[("source-grouped", "base")], H[("skeleton-grouped", "base")], H[("cellline-grouped", "base")]
best, ok = None, False
for c in ("+cell", "+cell+strain"):
    s, k, g = H[("source-grouped", c)], H[("skeleton-grouped", c)], H[("cellline-grouped", c)]
    passed = s >= GATE_REL * base_s and k >= GATE_REL * base_k and g >= GATE_GUARD * base_c
    print(f"\nGATE {c}: source {s:.3f} vs need {GATE_REL*base_s:.3f} | skeleton {k:.3f} vs need {GATE_REL*base_k:.3f} | guard {g:.3f} vs need {GATE_GUARD*base_c:.3f} -> {'PASS' if passed else 'fail'}")
    if passed and (best is None or s > H[("source-grouped", best)]): best, ok = c, True
print("\nOffsets refitted on all data (for interpretation / submission):")
inner = np.zeros(NP)
for ia, ib in KFold(NFOLD, shuffle=True, random_state=SEEDS[0]).split(np.arange(NP)):
    mi = lgb.LGBMRegressor(random_state=SEEDS[0], **LGB).fit(X[ia], y[ia], sample_weight=W[ia])
    inner[ib] = np.clip(mi.predict(X[ib]), 0.0, float(y[ia].max()))
r_cell_full = offsets(np.arange(NP), inner, cell); r_str_full = offsets(np.arange(NP), inner, vstr)
for l, v in sorted(r_cell_full.items(), key=lambda t: -t[1]):
    print("   cell %-10s x%.2f  (n=%d)" % (l, v, int((cell == l).sum())))
print("  ", {l: round(v, 2) for l, v in r_str_full.items()})
if ok:
    print(f"\nGATE PASSED ({best}) -> building submission_021.csv on top of 018's base predictions")
    te = pd.read_csv(ROOT / "data/test.csv", usecols=["index", "SMILES", "strain", "Culture"])
    te_cell = np.array([parse_cell(c, s) for c, s in zip(te.Culture, te.strain)])
    te_str = np.array([parse_strain(s) for s in te.strain])
    sub = pd.read_csv(ROOT / "experiments/018_ad_capped_poisson/submission_018_capped.csv")
    p = sub["SI VACV"].values * np.array([r_cell_full.get(c, 1.0) for c in te_cell])
    if best == "+cell+strain": p = p * np.array([r_str_full.get(s, 1.0) for s in te_str])
    print("  base mean %.1f sigma %.1f -> adjusted mean %.1f sigma %.1f" % (sub['SI VACV'].mean(), sub['SI VACV'].std(), p.mean(), p.std()))
    print("  test cell lines with no offset (r=1):", sorted(set(te_cell) - set(r_cell_full)))
    pd.DataFrame({"index": sub["index"], "SI VACV": p}).to_csv(OUT / "submission_021.csv", index=False)
    pd.DataFrame({"index": sub["index"], "cell": te_cell, "vstrain": te_str,
                  "base": sub["SI VACV"].values, "adjusted": p}).to_csv(OUT / "test_predictions_detail.csv", index=False)
else:
    print("\nGATE NOT PASSED -> no submission written (as declared a priori).")
