# Evaluation plan

The project keeps the original 30-candidate budget in each model/view and
the existing shared customer partitions and CV folds. A recovery run used archived folds and filled missing folds. A compatibility
probe on development data then found a small macOS/Windows random-forest
fold discrepancy. The final analysis therefore scores every candidate in
one environment, with preprocessing fitted within each fold.

Per model/view, select the highest mean fold average precision (AP),
breaking exact ties by lower mean Brier score and then candidate ID. Fit
each selected configuration on the training partition. Choose the overall
model by validation AP, breaking exact ties by simpler view (A, B, C),
then family order (LR, RF, HGB). Keep all nine rankings in the planned
held-out comparison. Freeze the models and rules before scoring the test
partition once. Training rows alone fit the models at both stages.

Take the top ceil(qN) at 5%, 10%, and 20% with ascending ID as tie break.
Latest-status ranking uses positive delay codes in descending order and
ties all nonpositive codes. Also report expected capture under uniform ordering
within the latest-status cutoff block as a sensitivity check. Random capture is the exact uniform-selection
expectation. Use 1,000 paired percentile group-bootstrap draws with seed
42, directly recomputing ranks and capacity on each draw. The intervals
condition on fitted models and the selection protocol.

The main workload comparison is the validation-selected primary model
versus the latest-status rule at 10% review capacity. Keep all three
within-family B minus A and C minus B AP contrasts. Intervals are pointwise.
A one-class bootstrap draw is skipped.

The path analysis compares recent and earlier three-month counts of delay
codes at least 2, and repeats at cutoff 1 for sensitivity. Group by exact
latest status and flag cells under 100 customers. Report latest status 0 as
the worked cohort already explored in training, alongside the full export.
The cohort analysis is descriptive.

Execution order: finish and audit CV, fit and verify validation, freeze
parameters and scope, score the held-out test, generate and check the report,
then publish the verified Git repository.
