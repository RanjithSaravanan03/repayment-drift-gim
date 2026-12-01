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
                        f"{held.AP:.3f} & {held.ROC_AUC:.3f} & {held.Brier:.3f} & {held.log_loss:.3f}")
    latex_table("model_table.tex", "Cross-validation, validation, and test performance. Bold marks the frozen primary model.",
                "tab:models", "lrrrrrr", r"Model & CV AP & Val. AP & Test AP & AUC & Brier & Log loss", rows)

    paired = pd.read_csv(results / "test_paired.csv").query("analysis == 'AP'").set_index("contrast")
    def interval(key):
        row = paired.loc[key]
        return f"{row.estimate:+.3f} [{row.lower:+.3f}, {row.upper:+.3f}]"

    rows = [f"{family} & {interval(model + ':B-A')} & {interval(model + ':C-B')}"
            for model, family in MODEL_NAMES.items()]
    latex_table("contrast_table.tex", "Held-out AP differences with pointwise paired 95\\% group-bootstrap intervals.",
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
        rows.append(" & ".join([path.capitalize(), *row]))
    latex_table("path_table.tex", "Defaults among latest-status-0 customers by path. * Fewer than 100 customers.",
                "tab:paths", "lll", r"Path & Validation & Test", rows)

    cap = pd.read_csv(results / "test_capacity.csv").set_index(["predictor", "capacity"])
    rows = []
    for q in (.05, .10, .20):
        selected, latest, random = (cap.loc[(label, q)] for label in (winner, "latest", "random"))
        rows.append(
            f"{100*q:.0f}\\% & {selected.k:.0f} & {selected.captured:.0f} & {latest.captured:.0f} & "
            f"{random.captured:.1f} & {100*selected.precision:.1f}\\% & {100*selected.recall:.1f}\\%"
        )
    latex_table("capacity_table.tex", "Held-out defaults captured at equal review capacities. Precision and recall refer to the primary model.",
                "tab:capacity", "rrrrrrr", r"Share & Slots & Model & Latest & Random & Prec. & Recall", rows)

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
