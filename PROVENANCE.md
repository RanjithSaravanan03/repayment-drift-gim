# Provenance

The study design, source files, and initial Windows analyses came from
the supplied AMLBT Repayment Drift project. The continuation retains the
original CSV, split and CV assignments, engineer-defined features,
and candidate definitions. Original outputs are archived under history/.

The recovery audit first reconciled 375 original fold scores and 230
previously saved expanded-search fold scores, then computed the remaining
745. A development spot check matched one archived logistic-regression fold
exactly. One random-forest spot check differed by 0.000140 AP across the
original Windows run and the macOS continuation. The cause of the small
difference was not isolated. To avoid mixing fold score environments for
candidate selection, the final search recomputed all 1,350 scores using the
locked environment. The existing training/validation/test and CV folds
were retained.

The exact 23-predictor grouping was verified from the source predictor
columns across all partitions. The stored split and training CV grouping
have zero crossings. The input originated as a CSV export of the UCI
workbook; source predictor and development-label equality were independently
checked against the downloaded workbook.

An independent problem-level methods check used Claude Opus 5.5 through
Antigravity. It reviewed a protocol description without workspace access.
The earlier configured Gemini/Claude model IDs were unavailable in the CLI.
Relevant advice included auditing exact-profile group integrity, checking
comparability of archived folds, exposing the latest-status boundary
tie sensitivity, and limiting interpretation to one customer panel.
The resulting report discloses AI help without asserting a text-detector
percentage or making an author attestation on the team's behalf.

After the frozen test completed, the full 30,000-row CSV was matched to
the official UCI workbook. Released validation and test metrics and
capacity counts were independently recomputed from the saved predictions.
The freeze and test completion records link predictions and study inputs
with SHA-256 checksums.
