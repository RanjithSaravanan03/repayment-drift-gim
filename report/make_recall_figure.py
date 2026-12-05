"""Rebuild the validation recall figure from the repository's saved XGBoost scores."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    args = parser.parse_args()
    source = pd.read_csv(args.predictions)
    ranked = source.sort_values(["XGB_C", "ID"], ascending=[False, True])
    assert ranked.ID.is_unique
    customers = len(ranked)
    counts = ranked["default"].cumsum().to_numpy()
    defaults = counts[-1]
    assert (customers, defaults) == (6000, 1360)
    review_slots = [600, int(np.searchsorted(counts, .9 * defaults) + 1)]
    assert (review_slots[1], counts[599], counts[review_slots[1]-1]) == (4020, 431, 1224)

    fig, ax = plt.subplots(figsize=(3.7, 1.82), layout="constrained")
    ax.plot(np.arange(customers + 1) / customers, np.r_[0, counts] / defaults,
            color="#184886", linewidth=1.9, label="XGBoost")
    for (k, label, offset) in zip(review_slots, ("10% reviewed\n31.7% recall",
                                                  "67% reviewed\n90% recall"),
                                 ((8, -4), (6, -23))):
        x, y = k / customers, counts[k - 1] / defaults
        ax.vlines(x, 0, y, colors="#7b8087", linestyles="dotted", linewidth=.8)
        ax.scatter(x, y, color="#184886", s=17, zorder=3)
        ax.annotate(label, (x, y), xytext=offset, textcoords="offset points",
                    fontsize=8, color="#25282c")
    ax.set(xlabel="Accounts reviewed", ylabel="Defaults found (recall)",
           xlim=(0, 1), ylim=(0, 1.02), xticks=np.linspace(0, 1, 6), yticks=np.linspace(0, 1, 6))
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.tick_params(labelsize=8)
    ax.grid(axis="y", linewidth=.6, color="#e3e5e8")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(Path(__file__).with_name("recall.pdf"), metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
