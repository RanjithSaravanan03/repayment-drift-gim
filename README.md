# Repayment Drift

When a collections team can review only a fraction of its customers,
does a six-month account history improve next-month credit-card default
ranking over the latest month alone? This course project compares a
latest-month snapshot (A), raw six-month history (B), and history with
18 engineered summaries (C) across logistic regression, random forest,
and histogram gradient boosting.

- [Complete project story, including the validation follow-ups](PROJECT_STORY.md)
- [Original presentation script](STORY.md)
- [Neural models and frozen LSTM feature experiment](followups/neural/README.md)
- [Final report (PDF)](report/main.pdf) and [LaTeX source](report/main.tex)
- [Frozen evaluation choices](results/freeze.json) and [evaluation design](DESIGN.md)
- [Dataset and checksum](data/README.md), [customer splits](design/split_assignments.csv), [training folds](design/training_cv_assignments_v1.csv), and [fold results](results/cv_folds.csv)
- [Saved test predictions](results/test_predictions.csv) and [paired comparisons](results/test_paired.csv)

## Reproduce the experiment

Use Python 3.13. The attributed dataset is included and the run checks
its SHA-256 before reading a partition. Python setup and commands below
assume you are at the repository root.

~~~sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m unittest discover -s tests

python experiment.py tune --fresh --workers 4 --out runs/reproduction
python experiment.py validate --out runs/reproduction
python experiment.py test --out runs/reproduction
~~~

The first command that runs the experiment evaluates 270 candidates on five
training folds. The number of workers controls simultaneous candidate fits.
Fold files are saved as each fit completes. Rerunning the tuning command
with the same arguments resumes that search. Omit the fresh flag to
reconstruct the earlier mixed Windows/macOS recovery run. The released
results use the fresh run in one environment.

Validation records the winning configuration for each pair and selects the
overall primary model using validation average precision. The test command
checks the frozen code, manifests, and inputs before opening the test
partition for scoring. Each output directory supports one test execution.
Use a separate output directory for an independent reproduction. Minor
floating-point or tie differences across platforms are possible.

To rebuild the supplied report with the released results, run the following
commands with Python dependencies and a LaTeX distribution with IEEEtran
installed.

~~~sh
python report/make_tables.py --results results
python report/make_recall_figure.py followups/xgboost/validation_predictions.csv
cd report
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
~~~

The result summary paragraphs in main.tex describe the released run.
For a materially different reproduction, review those paragraphs against
the new tables before reusing the manuscript.

## Project files

| Location | Contents |
| --- | --- |
| data/ | Attributed UCI CSV and source details |
| design/ | Frozen customer splits, training folds, feature definitions, and candidate plan |
| history/ | Original Windows development results used in the recovery audit |
| results/ | Final fold-level CV, selected hyperparameters, metrics, path rates, capacity analysis, paired intervals, and customer predictions |
| report/ | IEEE LaTeX, generated tables, figure, and compiled PDF |
| experiment.py | Training, validation, and one-time test entry points |
| features.py and evaluate.py | Original feature definitions and paired analysis |
| tests/ | Checks for split and feature compatibility, capacity logic, and bootstrap behavior |

The study uses one historical customer panel. The reported test is a
customer holdout within that panel. Review capture concerns recorded
defaults. It does not estimate the effect of a collection intervention.

See [provenance](PROVENANCE.md) for the run and review record.
