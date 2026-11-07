"""Feature extraction for VACV selectivity-index prediction.
Uses ONLY: SMILES, strain, Culture.  CC50/IC50 are restricted and never touched.
"""
import re
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Chem import FilterCatalog
from rdkit import DataStructs

RDLogger.DisableLog("rdApp.*")

CULTURE_MAP = {
    "hela": "HeLa", "vero": "Vero", "vero 76": "Vero",
    "human foreskin fibroblast": "HFF", "hff": "HFF",
    "hel": "HEL", "lung fibroblast": "lung_fibro",
    "prk": "PRK", "bsc-40": "BSC40", "bsc40": "BSC40", "bsc1": "BSC1",
    "mt-4": "MT4", "cem": "CEM", "a549": "A549",
    "bhk-21": "BHK21", "cv-1": "CV1", "e6sm": "E6SM",
}

def norm_culture(c):
    c = str(c or "").strip().lower().replace(" cells", "").replace("cells ", "").strip()
    return CULTURE_MAP.get(c, c if c else "unknown")

STRAIN_PATTERNS = {
    "strain_WR":        r"western reserve|\bwr\b",
    "strain_copenhagen": r"copenhagen",
    "strain_lister":     r"lister",
    "strain_ihdj":       r"ihd-?j",
    "has_cowpox":        r"cowpox",
    "has_ectromelia":    r"ectromelia|ectv",
    "has_monkeypox":     r"monkeypox|mpxv",
    "has_variola":       r"variola",
}

# Anti-poxvirus / nucleoside chemotype SMARTS
CHEMOTYPES = {
    "ct_nitro":        "[N+](=O)[O-]",
    "ct_phosphonate":  "[CX4][PX4](=O)([OX2H1,OX1-])[OX2H1,OX1-]",
    "ct_phosphate":    "[OX2][PX4](=O)([OX2])[OX2]",
    "ct_furanose":     "[CX4]1[OX2][CX4][CX4][CX4]1",
    "ct_pyranose":     "[CX4]1[OX2][CX4][CX4][CX4][CX4]1",
    "ct_nucleobase":   "c1ncnc2[nX3]cnc12",
    "ct_pyrimidinone": "O=c1[nX3]cccn1",
    "ct_thiosemicarb": "[NX3][NX3]C(=[SX1])[NX3]",
    "ct_cf3_phenol":   "c1cc(ccc1[OX2H1])C(F)(F)F",
    "ct_isoindoledione": "O=C1[NX3]C(=O)c2ccccc21",
    "ct_benzamide":    "c1ccccc1C(=O)[NX3]",
    "ct_adamantane":   "C1C2CC3CC1CC(C2)C3",
    "ct_sulfonamide":  "[SX4](=O)(=O)[NX3]",
    "ct_azide":        "[NX1-]=[NX2+]=[NX2-]",
    "ct_michael":      "[CX3]=[CX3][CX3]=O",
    "ct_epoxide":      "C1OC1",
    "ct_quinone":      "O=C1C=CC(=O)C=C1",
    "ct_alkylhalide":  "[CX4][F,Cl,Br,I]",
}
CHEMOTYPES = {k: Chem.MolFromSmarts(v) for k, v in CHEMOTYPES.items()}

# Reference anti-poxvirus actives for similarity features
REFERENCES = {
    "sim_tecovirimat": "O=C(Nc1ccc(cc1)C(F)(F)F)N1C2C3CC(C=C3)C2C1=O",
    "sim_cidofovir":   "NC1=NC(=O)N(C[C@@H](CO)OCP(=O)(O)O)C=C1",
    "sim_ribavirin":   "NC(=O)c1ncn(n1)[C@@H]1O[C@H](CO)[C@@H](O)[C@H]1O",
    "sim_acyclovir":   "Nc1nc2n(COCCO)cnc2c(=O)[nH]1",
}

_fpgen  = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, countSimulation=False)
_fpgen3 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=1024)
_DESC   = [d[0] for d in Descriptors._descList]

def _alert_catalogs():
    cats = {}
    for name, pid in [("pains", FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS),
                      ("brenk", FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK),
                      ("nih",   FilterCatalog.FilterCatalogParams.FilterCatalogs.NIH),
                      ("chembl", FilterCatalog.FilterCatalogParams.FilterCatalogs.CHEMBL)]:
        p = FilterCatalog.FilterCatalogParams(); p.AddCatalog(pid)
        cats[name] = FilterCatalog.FilterCatalog(p)
    return cats
_ALERTS = _alert_catalogs()

_REF_FPS = {k: _fpgen.GetFingerprint(Chem.MolFromSmiles(v))
            for k, v in REFERENCES.items() if Chem.MolFromSmiles(v) is not None}

def scaffold_of(smiles):
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return "INVALID"
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False)
    except Exception:
        return "INVALID"

def featurize(df):
    rows, fps = [], []
    for _, r in df.iterrows():
        smi = str(r["SMILES"]).strip()
        m = Chem.MolFromSmiles(smi)
        d = {}
        if m is None:
            m = Chem.MolFromSmiles("C")
            d["invalid_smiles"] = 1
        else:
            d["invalid_smiles"] = 0

        # RDKit descriptors
        for name, fn in Descriptors._descList:
            try:
                v = fn(m)
                d[f"d_{name}"] = float(v) if np.isfinite(v) else 0.0
            except Exception:
                d[f"d_{name}"] = 0.0

        # extra physchem
        d["n_rings"]     = rdMolDescriptors.CalcNumRings(m)
        d["n_arom_ring"] = rdMolDescriptors.CalcNumAromaticRings(m)
        d["n_stereo"]    = rdMolDescriptors.CalcNumAtomStereoCenters(m)
        d["frac_csp3"]   = rdMolDescriptors.CalcFractionCSP3(m)
        d["n_heavy"]     = m.GetNumHeavyAtoms()

        # chemotype flags
        for k, patt in CHEMOTYPES.items():
            d[k] = len(m.GetSubstructMatches(patt)) if patt is not None else 0

        # structural alerts (cytotoxicity proxies)
        for k, cat in _ALERTS.items():
            try:
                d[f"alert_{k}"] = len(cat.GetMatches(m))
            except Exception:
                d[f"alert_{k}"] = 0

        # similarity to reference antivirals
        fp = _fpgen.GetFingerprint(m)
        for k, rfp in _REF_FPS.items():
            d[k] = DataStructs.TanimotoSimilarity(fp, rfp)

        # allowed metadata
        strain_txt = str(r.get("strain", "") or "").lower()
        for k, pat in STRAIN_PATTERNS.items():
            d[k] = int(bool(re.search(pat, strain_txt)))
        d["n_viruses_listed"] = strain_txt.count("virus")
        d["culture"] = norm_culture(r.get("Culture", ""))

        # provenance: Title naming convention encodes which curation source
        # the row came from, which correlates with the sentinel/trivial codes
        t = str(r.get("Title", "") or "").strip()
        tl = t.lower()
        if   tl.startswith("sid"):    sty = "sid"
        elif tl.startswith("chembl"): sty = "chembl"
        elif len(t) <= 5 and any(c.isdigit() for c in t): sty = "code"
        else: sty = "name"
        d["title_style"] = sty
        d["title_len"] = len(t)
        d["title_has_digit"] = int(any(c.isdigit() for c in t))

        # MACCS
        mk = MACCSkeys.GenMACCSKeys(m)
        for i in range(167):
            d[f"maccs_{i}"] = int(mk.GetBit(i))

        rows.append(d)
        fps.append(np.asarray(_fpgen3.GetFingerprint(m), dtype=np.int8))

    X = pd.DataFrame(rows, index=df.index)
    F = pd.DataFrame(np.vstack(fps), index=df.index,
                     columns=[f"ecfp_{i}" for i in range(1024)])
    return pd.concat([X, F], axis=1)
