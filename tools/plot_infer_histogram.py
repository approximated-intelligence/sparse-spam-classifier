import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

SIGMA_PCTS = (
    0.134989803,
    2.275013195,
    15.865525393,
    50.0,
    84.134474607,
    97.724986805,
    99.865010197,
)
SIGMA_HEADERS = ("-3s", "-2s", "-1s", "0s", "+1s", "+2s", "+3s")


def _print_sigma_table(
    rows_meta: list[tuple[str, np.ndarray]],
    cols: list[tuple[str, np.ndarray, tuple[float, float, float]]],
    n_tot: int,
) -> None:
    hdr = (
        f"{'Metric':<18} | {'Subset':<14} | {'n':>7} | {'%':>5} | {'min':>6} | "
        + " | ".join(f"{h:>6}" for h in SIGMA_HEADERS)
        + f" | {'max':>6}"
    )
    print(hdr)
    print("-" * len(hdr))
    for metric_name, values in rows_meta:
        for col_title, mask, _ in cols:
            sub = values[mask]
            cnt = len(sub)
            pct = 100.0 * cnt / max(n_tot, 1)
            if cnt == 0:
                empty_vals = " | ".join(
                    f"{'-':>6}" for _ in range(len(SIGMA_HEADERS) + 2)
                )
                print(
                    f"{metric_name:<18} | {col_title:<14} | {0:>7} | {0.0:5.1f} | {empty_vals}"
                )
                continue
            qs = np.percentile(sub, SIGMA_PCTS)
            q_str = " | ".join(f"{q:6.4f}" for q in qs)
            print(
                f"{metric_name:<18} | {col_title:<14} | {cnt:>7} | {pct:5.1f} | {float(sub.min()):6.4f} | {q_str} | {float(sub.max()):6.4f}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Read infer_maildir TSV from stdin, print ±3σ quantiles, and render a Seaborn 3x4 histogram PNG."
    )
    parser.add_argument(
        "--title", type=str, default=None, help="Optional title label for the figure"
    )
    parser.add_argument(
        "--bins",
        type=int,
        default=50,
        help="Number of histogram bins per subset (default: 50)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="triage_hist.png",
        help="Output PNG path (default: triage_hist.png)",
    )
    parser.add_argument(
        "--log-y",
        action="store_true",
        help="Also use log scale on the UNC subplot y-axis",
    )
    args = parser.parse_args()
    inferred_list: list[str] = []
    hm_list: list[float] = []
    sp_list: list[float] = []
    prob_list: list[float] = []
    reader = csv.DictReader(sys.stdin, delimiter="\t")
    for row in reader:
        if not row or "inferred_label" not in row:
            continue
        inferred_list.append(row["inferred_label"].strip())
        hm_list.append(float(row["ham_logit"]))
        sp_list.append(float(row["spam_logit"]))
        prob_list.append(float(row["spam_prob"]))
    if not inferred_list:
        print("No rows read from stdin.", file=sys.stderr)
        sys.exit(1)
    inferred = np.array(inferred_list)
    hm = np.array(hm_list, dtype=np.float64)
    sp = np.array(sp_list, dtype=np.float64)
    prob = np.array(prob_list, dtype=np.float64)
    n_tot = len(inferred)
    c_all, c_ham, c_unc, c_spam = sns.color_palette("muted", n_colors=4)
    cols = [
        ("Marginal (ALL)", np.ones(n_tot, dtype=bool), c_all),
        ("Inferred: HAM", inferred == "HAM", c_ham),
        ("Inferred: UNC", inferred == "UNC", c_unc),
        ("Inferred: SPAM", inferred == "SPAM", c_spam),
    ]
    rows_meta = [
        ("ham_logit (col 2)", hm),
        ("spam_logit (col 3)", sp),
        ("spam_prob (col 4)", prob),
    ]
    _print_sigma_table(rows_meta, cols, n_tot)
    logit_col_xlims: list[tuple[float, float]] = [
        (-15.0, 15.0),
        (-15.0, 0.0),
        (-1.5, 1.5),
        (0.0, 15.0),
    ]
    sns.set_theme(style="whitegrid", context="notebook", font_scale=0.9)
    fig, axes = plt.subplots(3, 4, figsize=(16.5, 11.2), constrained_layout=True)
    for r_idx, (metric_name, values) in enumerate(rows_meta):
        row_cols = [cols[0], cols[3], cols[2], cols[1]] if r_idx == 0 else cols
        for c_idx, (col_title, mask, color) in enumerate(row_cols):
            ax = axes[r_idx, c_idx]
            sub = values[mask]
            cnt = len(sub)
            pct = 100.0 * cnt / max(n_tot, 1)
            if r_idx < 2:
                x_lo, x_hi = logit_col_xlims[c_idx]
            elif cnt > 0:
                x_lo, x_hi = (float(sub.min()), float(sub.max()))
                if x_hi <= x_lo:
                    x_lo, x_hi = (x_lo - 0.5, x_hi + 0.5)
            else:
                x_lo, x_hi = (0.0, 1.0)
            n_bins = args.bins * 2 if c_idx == 0 else args.bins
            edges = np.linspace(x_lo, x_hi, n_bins + 1)
            if cnt > 0:
                sns.histplot(
                    x=sub,
                    bins=edges,
                    color=color,
                    alpha=0.85,
                    edgecolor="white",
                    linewidth=0.4,
                    kde=False,
                    ax=ax,
                )
                s_m3, s_m2, s_m1, s_0, s_p1, s_p2, s_p3 = np.percentile(sub, SIGMA_PCTS)
                ax.axvline(
                    s_m3,
                    color="#94a3b8",
                    linestyle=(0, (1, 2)),
                    linewidth=1.0,
                    label=f"±3σ={s_m3:.3f}/{s_p3:.3f}",
                )
                ax.axvline(s_p3, color="#94a3b8", linestyle=(0, (1, 2)), linewidth=1.0)
                ax.axvline(
                    s_m2,
                    color="#64748b",
                    linestyle=":",
                    linewidth=1.1,
                    label=f"±2σ={s_m2:.3f}/{s_p2:.3f}",
                )
                ax.axvline(s_p2, color="#64748b", linestyle=":", linewidth=1.1)
                ax.axvline(
                    s_m1,
                    color="#334155",
                    linestyle="-.",
                    linewidth=1.1,
                    label=f"±1σ={s_m1:.3f}/{s_p1:.3f}",
                )
                ax.axvline(s_p1, color="#334155", linestyle="-.", linewidth=1.1)
                ax.axvline(
                    s_0,
                    color="#0f172a",
                    linestyle="--",
                    linewidth=1.4,
                    label=f"0σ={s_0:.3f}",
                )
                ax.legend(
                    loc="upper center",
                    fontsize=7.0,
                    frameon=True,
                    facecolor="white",
                    framealpha=0.92,
                )
            else:
                ax.text(
                    0.5,
                    0.5,
                    "empty",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                    color="#64748b",
                )
            if cnt > 0:
                ax.set_yscale("log")
            ax.set_xlim(x_lo, x_hi)
            sns.despine(ax=ax, top=True, right=True)
            ax.set_title(
                f"{col_title}\n(n={cnt:,}, {pct:.1f}%)",
                fontsize=10.5,
                fontweight="bold",
            )
            ax.set_ylabel(
                f"{metric_name}\nCount" if c_idx == 0 else "",
                fontsize=9.5,
                fontweight="bold",
            )
            ax.set_xlabel(
                "Probability" if r_idx == 2 else "Logit" if r_idx == 1 else "",
                fontsize=9.5,
            )
    max_y = max((ax.get_ylim()[1] for ax in axes.flat), default=10.0)
    for ax in axes.flat:
        ax.set_ylim(0.8, max(max_y * 1.15, 2.0))
    prefix = f"{args.title} — " if args.title else ""
    fig.suptitle(
        f"{prefix}Maildir Triage Score Distributions & ±3σ Quantiles (total n={n_tot:,})",
        fontsize=12.5,
        fontweight="bold",
    )
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(
        f"Saved 3x4 Seaborn histogram figure to {out_path} (n={n_tot:,})",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
