"""Where does the remaining OOF squared error of 003 (random CV, AVG) come from?  Run after run.py."""
import importlib.util, sys, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("e3", ROOT / "experiments/003_knn_in_source_stack/run.py")
src = open(spec.origin).read().split("rows = []\nschemes")[0]            # reuse definitions only, skip the CV/test run
ns = {"__file__": spec.origin}; exec(compile(src, spec.origin, "exec"), ns)
y, s, tr, SEEDS, SENT, C_all = ns["y"], ns["s"], ns["tr"], ns["SEEDS"], ns["SENT"], ns["C_all"]
fn = lambda sd: StratifiedKFold(5, shuffle=True, random_state=sd).split(np.zeros(len(y)), s)
p = ns["cv_eval"](fn)["AVG (final)"]
err = (y - (p * SENT + (1 - p) * C_all)) ** 2
d = pd.DataFrame({"src": ns["src_tr"], "s": s, "p": p, "err": err, "maxsim": ns["SIM_tr"].copy().__array__().argsort(1)[:, -2] * 0})
tot = err.sum()
print(f"total OOF SSE share: outlier row {err[y == y.max()].sum()/tot:.1%} | false negatives (s=1,p<0.5) {err[(s==1)&(p<.5)].sum()/tot:.1%} | "
      f"hedged s=1,0.5<=p<0.9 {err[(s==1)&(p>=.5)&(p<.9)].sum()/tot:.1%} | false positives (s=0,p>=.5) {err[(s==0)&(p>=.5)].sum()/tot:.1%} | rest {err[(s==0)&(p<.5)&(y!=y.max())].sum()/tot:.1%}")
g = d.groupby("src").agg(n=("s", "size"), rate=("s", "mean"), sse=("err", "sum"), mean_p=("p", "mean")); g["sse_share"] = g.sse / tot
g.index = [i[:70] for i in g.index]
print("\nsources by share of error:"); print(g.sort_values("sse", ascending=False).head(8)[["n", "rate", "mean_p", "sse_share"]].round(2).to_string())
# are the hard sources 'mixed' (label not determined by source)?
mixed = g[(g.rate > .1) & (g.rate < .9)]
print(f"\nrows in mixed sources (10-90% no-IC50): {mixed.n.sum()} of {len(y)}, carrying {mixed.sse.sum()/tot:.1%} of the error")
