# Repayment Drift neural follow-up

This exploratory benchmark uses the existing grouped training folds and the
6,000-account validation partition. The published XGBoost C validation
predictions supply the reference. The script does not load the original test
partition.

The MLP sees View C directly. The supervised LSTM reads the six months in
calendar order and combines its final hidden state with the static and
engineered View C fields. A separate 24-coordinate LSTM encoder is trained to
predict the next observed month's status, bill and payment without default
labels. That encoder is frozen before XGBoost uses its features alongside View C.
The PCA hybrid adds 24 coordinates computed from the same monthly inputs.
Both encoders and all fitted preprocessing use only the fit side of each CV
fold, or the full training partition for validation scoring.

Each supervised neural model evaluates four width and epoch settings. Each
tree model evaluates the same four strongest XGBoost C candidates from the
prior training CV table. The mean fold AP selects a configuration for each
method. The validation queue contains 600 accounts with ascending ID on
score ties. The reported paired 95% percentile intervals use 1,000 bootstrap
draws of duplicate-profile groups with the fitted scores held fixed.

## Reproduce

Clone the private [Repayment Drift repository](https://github.com/RanjithSaravanan03/repayment-drift-gim).
Use the existing laptop Python environment and the package versions
recorded in config.json. The saved reference used an earlier software
configuration, so this run also refits plain XGBoost on the laptop as a
matched control. From this folder, pass the path to the repository checkout.

~~~sh
python run.py /path/to/repayment-drift --workers 5
~~~

Validation was already used in earlier follow-ups, so these results are
exploratory. None of the neural candidates is evaluated on a fresh test.
