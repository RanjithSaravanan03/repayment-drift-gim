# Repayment Drift
## What six months of credit-card history tell us about next-month default

### The problem begins with a queue

Imagine a collections team has 600 review slots and 5,996 accounts. Two customers have the same repayment status this month. One has been steady for six months. The other had repeated delays earlier in the year and has since improved. If the team can review only one account in ten, should those customers have the same priority?

That question turns default prediction into a ranking problem. The team needs a queue that puts more of the customers who will default near the front. We wanted to find out how much the queue improves when the model sees earlier months, whether engineered summaries of that history earn their place, and whether a more sophisticated model makes a practical difference at the same workload.

### Give the models three views of the same account

We used 30,000 records from the UCI Default of Credit Card Clients dataset. The accounts come from one Taiwanese issuer in 2005. Each row contains six monthly observations from April through September, plus a label for default in the following month. The account records include repayment status, statement balances, and payment amounts. The same two background inputs, age and credit limit, appear in every view. [UCI dataset](https://doi.org/10.24432/C55S3H)

| View | Inputs | What the model can see |
|---|---:|---|
| **A — Latest month** | 5 | Age, credit limit, and the latest repayment status, bill, and payment. |
| **B — Raw history** | 20 | Age, credit limit, and all six monthly repayment statuses, bills, and payments. |
| **C — History plus summaries** | 38 | All of B plus 18 summaries, including the longest delay run, changes in delay frequency, changes in bill balances, and stretches of zero payments. |

The comparison between **B and A** asks whether retaining the monthly records helps. The comparison between **C and B** asks whether giving the model explicit summaries helps it use information already in the records. We ran all three views through logistic regression, random forest, and histogram gradient boosting. Repeating the comparison across model families gives us a way to see whether a gain depends on the algorithm. [Exact feature definitions](design/feature_sets_A_B_C_v1.json)

### The experiment

We split the data into **18,004 training**, **6,000 validation**, and **5,996 held-out test** accounts. Identical predictor profiles stayed together in one partition and one training cross-validation fold. Each of the nine model-and-view combinations received 30 hyperparameter configurations on the same five training folds. Learned preprocessing was fitted on the training side of each fold.

The original search began on Windows. A spot check during recovery found a small difference when reproducing a random-forest fold on macOS, so we recomputed all **1,350 candidate-fold fits** in one environment. Within each model-and-view combination, mean training-fold average precision selected the configuration. We fitted the selected configurations on the training partition and chose histogram gradient boosting with View C as the primary model by validation average precision. We froze the choices before evaluating the test partition once. [Evaluation design](DESIGN.md) · [Frozen choices](results/freeze.json) · [Run provenance](PROVENANCE.md)

We looked at the rankings in two ways. **Average precision (AP)** summarizes the precision–recall tradeoff across the ranking. **Defaults captured at a fixed capacity** counts how many actual defaulters appear in the first 5%, 10%, or 20% of the queue. We compared those queues with a simple rule based on latest repayment status and with the expected capture from random selection. Paired 95% intervals resampled the same duplicate-profile groups for both sides of each comparison. Those intervals quantify variation in the evaluated cases with the fitted models held fixed.

### The held-out results

#### The raw history made the clearest difference

Average precision increased in every model family when we added the earlier months. The paired intervals for those improvements all stayed above zero. Adding the engineered summaries produced smaller gains, and each interval for that additional gain included zero.

| Model | Test AP, latest month | Test AP, raw history | Test AP, history plus summaries | AP gain from raw history, with paired 95% interval | Additional AP gain from summaries, with paired 95% interval |
|---|---:|---:|---:|---|---|
| Logistic regression | 0.5186 | 0.5606 | 0.5660 | +0.0420 [0.0267, 0.0573] | +0.0054 [−0.0060, 0.0163] |
| Random forest | 0.5409 | 0.5651 | 0.5689 | +0.0242 [0.0096, 0.0388] | +0.0038 [−0.0029, 0.0102] |
| Histogram gradient boosting | 0.5422 | 0.5698 | 0.5709 | +0.0276 [0.0146, 0.0405] | +0.0011 [−0.0077, 0.0096] |

The selected model had **0.5709 test AP**, **0.7883 ROC-AUC**, and a **0.1312 Brier score**. Its test AP lead over random forest C was about 0.0020, with a paired interval from −0.0054 to 0.0089. The comparison between feature views gave a clearer result than the contest between the two strongest original models. [Test metrics](results/test_metrics.csv) · [Paired test intervals](results/test_paired.csv)

#### Two accounts can have the same latest status and different histories

We returned to the example that started the project. Among test accounts with the same latest code of 0, **257 of 2,538** accounts on a stable path defaulted, a rate of **10.1%**. Among accounts with fewer flagged delay months in July–September than in April–June, **83 of 330** defaulted, a rate of **25.2%**. A flag meant a repayment code of at least 2. These are observed rates. Customers in the improving group had more flagged months earlier, which is information a single current status cannot convey. [Held-out path table](results/test_paths.csv)

#### The gain depends on the size of the queue

The held-out sample contained 1,316 defaults. This is how many each strategy would have put into a review queue of equal size.

| Review slots | Selected boosting model | Latest-status rule | Random selection, expected |
|---:|---:|---:|---:|
| 300 (5%) | 232 | 204 | 65.8 |
| **600 (10%)** | **431** | **422** | **131.7** |
| 1,200 (20%) | 695 | 637 | 263.4 |

At the main 600-slot capacity, the model found **nine additional defaults** versus the latest-status rule. The paired 95% interval was roughly **one to 22 additional defaults**. Of the 600 flagged accounts, 71.8% defaulted, and the queue covered 32.8% of all defaults on test.

Model choice and information choice are separate comparisons. Within histogram gradient boosting, the A, B, and C models caught **427, 426, and 431** defaults at the same 600-slot cutoff. Raw history clearly improved overall AP. Its effect at this particular cutoff was much smaller. [Test capacity results](results/test_capacity.csv) · [Paired test intervals](results/test_paired.csv)

### The follow-up experiments

After the held-out evaluation, we asked whether different tabular algorithms, combinations of models, or a different tuning criterion could improve the queue. These experiments reused the **same validation sample**. Their point estimates are useful development evidence, and the repeated comparisons make a fresh sample important for confirming any gain. The original test result above comes from histogram gradient boosting. The 431 captured by XGBoost below is a separate result on the 6,000-account validation sample.

**First, try XGBoost.** We evaluated 30 configurations for each of A, B, and C across the same five training folds. XGBoost C achieved **0.5626 validation AP** and caught **431 defaults in the top 600**. The original histogram boosting model had **0.5579 AP** and caught **426** on those same validation accounts. The paired interval for XGBoost's gain of five captured defaults ranged from seven fewer to ten more. Random forest C caught **430**, one behind XGBoost. [XGBoost validation results](followups/xgboost/validation_metrics.csv) · [Paired XGBoost comparisons](followups/xgboost/paired.csv)

**Then, combine the models.** We tried equal-weight blends of XGBoost and histogram boosting, XGBoost and random forest, and all three tree models. We also trained a logistic stack that learned to combine four models using only out-of-fold training predictions.

| Method | Validation AP | Defaults caught in top 600 |
|---|---:|---:|
| **XGBoost alone** | **0.5626** | **431** |
| Logistic stack | 0.5617 | 428 |
| XGBoost + random forest | 0.5612 | 428 |
| XGBoost + histogram boosting | 0.5602 | 427 |
| Three-tree blend | 0.5609 | 426 |

The logistic stack had a slightly lower Brier score, a measure of squared probability error. XGBoost alone still ranked more defaulters into the top 600. All paired capture intervals against XGBoost included zero. [Ensemble results](followups/ensembles/validation_metrics.csv) · [Paired ensemble comparisons](followups/ensembles/paired.csv)

**Finally, try other models and tune for the queue.** We compared XGBoost, LightGBM, CatBoost, and an approximate RBF support-vector machine on View C. Each family got 30 configurations on the same five folds. We selected one configuration per family by mean fold AP and one by mean fold precision among the top 10%. Each model still trained with its usual loss. The selection rule decided which hyperparameters advanced to validation.

| Model | Validation AP when selected by AP | Top-600 capture when selected by AP | Top-600 capture when selected by top-10% precision |
|---|---:|---:|---:|
| **XGBoost** | **0.5626** | **431** | 426 |
| LightGBM | 0.5596 | 428 | 424 |
| CatBoost | 0.5607 | 427 | 420 |
| Approximate RBF SVM | 0.5449 | 428 | 423 |

Selecting directly for the queue produced **four to seven fewer captured defaults** across the four families on validation. Every paired interval for those capture differences included zero. CatBoost had the highest validation ROC-AUC in this comparison, while XGBoost led on AP and the 600-slot queue. We used one-hot encoding for the tree models, so the CatBoost result covers that setup. The SVM used a Nyström approximation to the RBF kernel. [Model comparison](followups/model-comparison/validation_metrics.csv) · [Selected hyperparameters](followups/model-comparison/selected_configurations.csv) · [Paired tuning-rule comparisons](followups/model-comparison/paired_tuning_rules.csv)

### What I would tell the collections team

Start with what the team controls. Retain the monthly records, specify how many accounts can actually be reviewed, and judge a model against a credible status-based queue at that same size. This project gives a defensible reason to preserve more history and a measured estimate of the additional defaults the original model surfaced. It gives a smaller and less certain reason to switch from the original boosting model to a follow-up model.

The data cover one issuer and one historical window. The study measures who would have appeared in the review queue and subsequently defaulted. A later cohort would show how well the ranking travels over time, and an intervention study would answer whether contacting the accounts changes repayment.

[IEEE report](report/main.pdf) · [Project repository](https://github.com/RanjithSaravanan03/repayment-drift-gim)
