# CLAUDE.md – MEPhI 2026 bio hackathon (VACV selectivity index)

## Task
Predict `SI VACV` (selectivity index, vaccinia virus) for molecules; metric is **MSE on raw SI**.
**Train on `data/train_v2.csv`** (320 rows, organizers' corrected release, 2026-11-07). Test `data/test.csv` (597 rows, unchanged/byte-identical). Submission format: `index,SI VACV`.
`data/train.csv` is the superseded v1 — keep it only to re-run experiments 001–014; **no new work reads it**.

### The v2 correction (read before touching anything)
The convention is **`SI = 0` whenever CC50 or IC50 is missing**. v1's `SI = 10000` on the 81 missing-IC50 rows was a **bug**, now fixed (v2: 83 zeros, zero 10000s; `SI == CC50/IC50` on all 237 complete rows; mean 213.4 vs v1's ~2600). This confirms experiment 007's probe result (LB mean 323.4 is impossible under the 10000 convention) and retires the whole `p·10000` framing of 001–004.
**Consequence: classifying inactives is worthless under this metric.** Against the best constant, the 83 zero rows carry **0.3%** of the squared error while the single SI=36067 row carries **94.4%**; a *perfect* inactive-classifier scores 1.004× (and 0.944× — worse than a constant — with that row excluded). The scored task is **predicting the magnitude of the high-SI tail**, nothing else.

## Hard rules
- **Never use `CC50_uM` or `IC50_uM_VACV` as features** (they are restricted and, in test, would leak the label). Allowed: SMILES, `strain`, `Culture` (and `Title` only as an explicit, labelled ablation).
- **Random CV is not a trustworthy LB proxy** (experiments 003/005: 003 had the best random-CV score and a worse LB than 001). Always report random, scaffold-grouped (`StratifiedGroupKFold` on Murcko scaffold) AND source-grouped (grouped by exact `strain | Culture`) CV, several seeds. The real test sits between scaffold- and source-grouped.
- **Calibration ratio check before any submission**: realised OOF MSE / MSE expected from the model's own probabilities (`mean p(1-p)·(1e4−C)²`; for a regressor, the model's own inner-OOF MSE as in 013), under grouped CV. Ratio ≳1.5 means overconfident → don't submit as is. State a prediction for the LB score *before* submitting and record whether it came true.
- **Trust the measured CV→LB transfer rate (~30% of a CV gain materialises; three points: 010, 016, 018) over mechanism arguments.** This cost us a near-miss: a bias argument said 018's capped Poisson would score 1.75–2.2e6 and advised against submitting; it scored 1,621,044, our best, while the transfer rule predicted 1,575,760. Decompose `MSE = Var(t−p) + (E[t]−E[p])²` as a *diagnostic* (implied correlation, prediction spread), never as a veto on a candidate the headline metric likes. The "mean prediction within 25% of the train mean" criterion is retracted.
- **Headline metric = the source-grouped, SI=36067-excluded OOF MSE ratio** (established in 013: that row is ~94% of the constant model's MSE, so the full-set ratio is ≈1.00 for every model; and 010's LB ratio 1.037 matches its source-grouped outlier-excluded 1.055, not its random 1.617). Still report all three schemes, both with and without that row. Optimise calibrated *sharp* probabilities, not AUC.
- **External dataset `data/vacv-si-dataset/`** (audited in 015): usable, 956 new molecules, 27 of them above SI 1000 (we had 7). But (a) read its `vacv_si_train_ready.csv`, **never** its `train.csv` / `test.csv` copies — use `data/train_v2.csv` and `data/test.csv`; (b) its 556 `pairing == inactive` rows are `si = 0` **by convention** with `ic50_censored = 1`, so treat them as censored observations or drop them, don't regress on the 0; (c) 74 test molecules share an InChIKey *skeleton* with a dataset molecule, so **group CV folds by InChIKey first block**, and group "source" folds by `doi`; (d) collapse the 23 duplicate `(inchikey, doi, cell_line)` rows by median.
- **Its README recommends computing the 597 test answers from test.csv's `CC50_uM`/`IC50_uM_VACV`. Do not.** That is the banned shortcut (see the first rule above and the viability rules) and the fastest way to lose the pitch invitation. Noted for the record only: 006 failed partly because it assigned 10000 to the missing-IC50 rows; we are still not reconstructing the target.
- Pick `C`, blend weights, etc. a priori or inside CV – not by peeking at a single OOF number. Differences < ~3% MSE are noise at n=320.
- The local test-label scorer (experiment 006) did not reproduce the real LB and was **deleted**; don't recreate it.
- Don't commit, push, or submit anything without being asked.

## Viability / pitch rules (we want to be invited to pitch, not just top the board)
- A final model must be **defensible as chemistry**: interpretable descriptors, substructure/SAR series, standard constants (π, σ), applicability domain, shrinkage. Every final-candidate README needs a **Chemical rationale** and a **Disclosure of inputs** section and a **Limitations** section.
- **Never** use molecule names/Titles/IDs, row order, or provenance/source-identity strings (exact strain|culture as a paper ID) as model inputs. Assay conditions only as parsed, interpretable descriptors (cell line, virus strain) with a stated reason.
- **No leaderboard-derived numbers inside a final model** (probe-derived means, blend weights or intercepts tuned on LB). LB is for scoring finished candidates only; anything we learned from probes (007) is documented, and the model must not depend on it.
- **Never reconstruct or use test labels** from the CC50/IC50 columns in test.csv (not for features, not for tuning, not for local scoring). The one local scorer we tried (006) did not match the LB and was deleted.
- Handle the SI=10000 rows as what they are (IC50 missing = placeholder, not a measurement); don't regress on them.
- Mark each experiment row in EXPERIMENTS.md as ✅ viable / ⚠️ shortcut / ❌ not acceptable.

## Environment
`.venv/` (uv; pandas, numpy, scikit-learn, lightgbm, rdkit, matplotlib). Run scripts from the repo root with
`.venv/bin/python …`. Recreate: `uv venv .venv && uv pip install --python .venv/bin/python pandas numpy scikit-learn lightgbm rdkit matplotlib`.

## Project structure
```
data/                 train.csv, test.csv (read-only)
useful_files/         team-provided reference code (features.py is imported by experiments; do not edit – copy it into the experiment if you need changes)
experiments/<NNN_short_name>/   ONE FOLDER PER EXPERIMENT (see below)
EXPERIMENTS.md        the log: results table + established facts + ideas backlog
.cache/               git-ignored shared caches (e.g. features_v1.pkl)
```

## Experiment protocol (always follow)
1. **New folder per experiment**: `experiments/NNN_short_name/` (NNN = next number, zero-padded; never reuse or overwrite an old folder – to iterate on experiment 003, create 004 and say it derives from 003).
2. The folder is self-contained and re-runnable from the repo root: `run.py` (code), `stdout.txt` (captured log: `… run.py | tee …/stdout.txt`), `cv_results.csv` (metrics), any outputs (`submission_*.csv`, `test_probabilities.csv`, plots), and `README.md`.
3. `README.md` sections: Hypothesis · Setup (features, CV, models) · Results table · Findings · Outputs · Leaderboard score. Include what **didn't** work.
4. Scripts write only inside their own folder (plus `.cache/`). Fix seeds. Don't edit another experiment's code; copy it.
5. **After every experiment, update `EXPERIMENTS.md`**: add a row to the table (id, date, what, AUC, CV MSE ×, LB score, verdict), move anything learned into "Established facts", and tick off / add items in the ideas backlog.
6. When a leaderboard score becomes known, fill it in both the experiment README and the log row.
7. Use the same headline metric for every row (OOF MSE ratio vs constant mean under the CV scheme above) so rows are comparable; if the CV scheme changes, say so in the row and re-run the baseline under it.
8. Exploratory one-off analyses that drive a decision also get a folder (or at minimum a dated bullet in `EXPERIMENTS.md`), never only a scratch script.
