"""Generate LaTeX tables and the capacity figure from the released results."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

REPORT = Path(__file__).resolve().parent
MODEL_NAMES = {"LR": "Logistic", "RF": "Forest", "HGB": "Boosting"}
STATUS_PATHS = ("stable", "improving", "deteriorating", "ambiguous")


def latex_table(filename, title, label, columns, header, rows):
    content = [
        r"\begin{table}[ht]", r"\centering\footnotesize",
        rf"\caption{{{title}}}", rf"\label{{{label}}}", rf"\begin{{tabular}}{{@{{}}{columns}@{{}}}}",
        r"\toprule", header + r" \\", r"\midrule",
        *(row + r" \\" for row in rows), r"\bottomrule", r"\end{tabular}", r"\end{table}",
    ]
    (REPORT / filename).write_text("\n".join(content) + "\n")


def main(results):
    frozen = json.loads((results / "freeze.json").read_text())
    winner = frozen["selected"]
    cv = pd.read_csv(results / "cv_candidates.csv").drop_duplicates("key").set_index("key")
    val = pd.read_csv(results / "validation_metrics.csv").set_index("predictor")
    test = pd.read_csv(results / "test_metrics.csv").set_index("predictor")
    rows = []
    for model, family in MODEL_NAMES.items():
        for view in "ABC":
            key = f"{model}_{view}"
            held = test.loc[key]
            label = f"{family} {view}"
            if key == winner:
                label = rf"\textbf{{{label}}}"
            rows.append(f"{label} & {cv.loc[key, 'average_precision']:.3f} & {val.loc[key, 'AP']:.3f} & "
                        f"{held.AP:.3f} & {held.ROC_AUC:.3f} & {held.Brier:.3f}")
    latex_table("model_table.tex", "Scores by input set. Bold marks the model chosen before the final test.",
                "tab:models", "lrrrrr", r"Model & CV AP & Val. AP & Test AP & AUC & Brier", rows)

    paired = pd.read_csv(results / "test_paired.csv").query("analysis == 'AP'").set_index("contrast")
    def interval(key):
        row = paired.loc[key]
        return f"{row.estimate:+.3f} [{row.lower:+.3f}, {row.upper:+.3f}]"

    rows = [f"{family} & {interval(model + ':B-A')} & {interval(model + ':C-B')}"
            for model, family in MODEL_NAMES.items()]
    latex_table("contrast_table.tex", "Changes in test AP with paired 95\\% intervals.",
                "tab:contrasts", "lll", r"Family & B minus A & C minus B", rows)

    rates = {
        split: pd.read_csv(results / f"{split}_paths.csv").query("PAY_0 == 0 and cutoff == 2").set_index("path")
        for split in ("validation", "test")
    }
    rows = []
    for path in STATUS_PATHS:
        row = []
        for table in rates.values():
            cell = table.loc[path]
            label = f"{cell.defaults}/{cell.customers} ({100 * cell.rate:.1f}\\%)"
            row.append(label + ("*" if cell.small_group else ""))
        rows.append(" & ".join([{"deteriorating": "Worsening", "ambiguous": "Mixed"}.get(path, path.capitalize()), *row]))
    latex_table("path_table.tex", "Defaults among customers whose latest code was 0. * Fewer than 100 customers.",
                "tab:paths", "lll", r"Path & Validation & Test", rows)

    cap = pd.read_csv(results / "test_capacity.csv").set_index(["predictor", "capacity"])
    rows = []
    for q in (.05, .10, .20):
        selected, latest, random = (cap.loc[(label, q)] for label in (winner, "latest", "random"))
        rows.append(
            f"{100*q:.0f}\\% & {selected.k:.0f} & {selected.captured:.0f} & {latest.captured:.0f} & "
            f"{random.captured:.1f} & {100*selected.precision:.1f}\\% & {100*selected.recall:.1f}\\%"
        )
    latex_table("capacity_table.tex", "Test defaults found at each review limit. Precision and recall are for the selected model.",
                "tab:capacity", "rrrrrrr", r"Share & Slots & Model & Latest & Random & Prec. & Recall", rows)

    predictions = pd.read_csv(results / "test_predictions.csv")
    predictions["latest"] = predictions.PAY_0.clip(lower=0)
    queue = predictions.sort_values([winner, "ID"], ascending=[False, True]).head(600)
    rule = predictions.sort_values(["latest", "ID"], ascending=[False, True]).head(600)
    added = queue[~queue.ID.isin(rule.ID)]
    removed = rule[~rule.ID.isin(queue.ID)]
    tie_rule = cap.loc[("latest_tie_expected", .10), "captured"]
    tie_gain = pd.read_csv(results / "test_paired.csv").query(
        "contrast == 'selected-latest_tie_expected' and capacity == .10 and metric == 'captured'"
    ).iloc[0]
    (REPORT / "review_check.tex").write_text(
        f"The two lists agreed on {600 - len(added)} accounts. The difference came down to "
        f"{len(added)} places. Of the accounts the model added, {added['default'].sum()} defaulted. "
        f"Of the accounts it dropped, {removed['default'].sum()} defaulted. "
        f"When all accounts tied at the cutoff had an equal chance of review, the status "
        f"rule was expected to find {tie_rule:.1f} defaults. The gain was "
        f"{tie_gain.estimate:.1f} defaults, with a paired 95\\% interval from "
        f"{tie_gain.lower:.1f} to {tie_gain.upper:.1f}. This gives a similar result to using customer IDs.\n"
    )

    # Compare the frozen model with one probability learned from training alone.
    design = REPORT.parent / "design"
    train_ids = pd.read_csv(design / "split_assignments.csv").query("split == 'train'").ID
    target = "default payment next month"
    labels = pd.read_csv(REPORT.parent / "data" / "credit_card_clients.csv", skiprows=1,
                         usecols=["ID", target]).set_index("ID")[target]
    train_rate = labels.loc[train_ids].mean()
    actual = predictions["default"]
    scored = predictions.assign(band=pd.cut(predictions[winner], [0, .10, .25, .50, .75, 1],
                                             include_lowest=True))
    bands = scored.groupby("band", observed=False).agg(
        accounts=("ID", "size"), predicted=(winner, "mean"), observed=("default", "mean")
    )
    band_names = [r"0--10\%", r"$>$10--25\%", r"$>$25--50\%", r"$>$50--75\%", r"$>$75--100\%"]
    rows = [f"{name} & {row.accounts:,} & {100 * row.predicted:.1f}\\% & {100 * row.observed:.1f}\\%"
            for name, row in zip(band_names, bands.itertuples(), strict=True) if row.accounts]
    latex_table("calibration_table.tex", "Predicted chances and actual default rates on the final test.",
                "tab:calibration", "lrrr", r"Score range & Accounts & Predicted & Actual", rows)
    (REPORT / "calibration_summary.tex").write_text(
        f"Giving everyone the training default rate ({100 * train_rate:.1f}\\%) produced a test Brier "
        f"score of {((actual - train_rate) ** 2).mean():.3f}. The chosen model scored "
        f"{((actual - predictions[winner]) ** 2).mean():.3f}.\n"
    )

    fig, ax = plt.subplots(figsize=(4.1, 2.4), layout="constrained")
    for label, legend, color, style, marker in [
        (winner, "Primary model", "#184886", "-", "o"),
        ("latest", "Latest status", "#a94b25", "--", "s"),
        ("random", "Random expectation", "#4f5459", ":", "^"),
    ]:
        frame = cap.loc[label]
        ax.plot(frame.index * 100, frame.captured, label=legend, color=color,
                linestyle=style, marker=marker, linewidth=1.7, markersize=4)
    ax.set(xlabel="Customers reviewed (%)", ylabel="Defaults captured", xticks=[5, 10, 20])
    ax.grid(axis="y", color="#dddddd", linewidth=.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(REPORT / "capacity.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=REPORT.parent / "results")
    main(parser.parse_args().results)
