# Additional tabular model comparison

Four families use the same engineered View C and the original five grouped
training folds. Each family gets 30 candidates, with one fixed candidate
grid reused for both selection criteria. XGBoost reuses the candidate grid
from the first follow-up.

The first criterion is mean fold average precision. The second is mean
fold precision at the top 10%, with the capacity rounded up on each fold.
Exact ties use the other criterion, then candidate index. Model fitting
still uses the estimator's usual objective. Only configuration selection
changes. Each validation queue takes the first 600 scores, ties ascending ID.

LightGBM, CatBoost and XGBoost use the original numeric passthrough and
one-hot encoding. The SVM uses standardized numeric features, a Nyström
RBF feature map, and a linear support-vector classifier. SVM comparisons
use margins as ranking scores. Native categorical CatBoost and exact
kernel SVM are outside this run.

The trained finalists are compared only on the previously used validation
partition. The paired percentile intervals hold the models fixed and
resample duplicate-profile groups, recalculating the queue in each draw.
The original held-out predictions and paper are unchanged.

From the repository root, install the packages recorded in environment.json
in addition to the original dependencies. Environments running LightGBM
on macOS must provide its OpenMP runtime.

~~~sh
python followups/model-comparison/run.py --workers 8
~~~

Local fold files are candidate checkpoints. The candidate table,
selected configurations, validation scores and metric tables record the
comparison. Use a fresh output copy if changing the design or inputs.

Generate the paired comparison of the two selection rules from the saved
validation scores with:

~~~sh
python followups/model-comparison/compare_tuning_rules.py
~~~
