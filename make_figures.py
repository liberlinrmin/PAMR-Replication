"""Rebuild Figures 1–3 from the accompanying tables with Matplotlib 3.11.2."""
from __future__ import annotations

import argparse
import csv
from math import isclose
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
SOURCES = HERE / "tables"

# Accessible Okabe-Ito-derived high-contrast palette on white (#FFFFFF)
INK = "#182833"
MUTED = "#485A66"
GRID = "#DCE4E8"
RULE = "#B6C4CC"
TEAL = "#0072B2"      # Blue (favors first / primary model accent)
VERMILION = "#D55E00" # Vermilion (positive / unfavorable shift or contrast)
BLUISH_GREEN = "#009E73"
PURPLE = "#CC79A7"
AMBER = "#E69F00"
SLATE = "#5B6E7A"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def fmt_signed(val: float) -> str:
    return f"{val:+.2f}".replace("-", "−")


def load_data() -> dict:
    z_metrics = {
        (r["model"], r["method"]): r
        for r in read_csv(SOURCES / "Z/supplement/metrics.csv")
        if r["kind"] == "edit"
    }
    z_paired = {
        (r["model"], r["method"], r["ref"]): r
        for r in read_csv(SOURCES / "Z/supplement/paired.csv")
        if r["kind"] == "edit"
    }
    z_census = {
        (r["model"], r["truth"], r["tier"]): r
        for r in read_csv(SOURCES / "Z/analysis/Z_edit_census.csv")
    }
    z_cand = {
        (r["model"], int(r["truth_in_candidates"])): r
        for r in read_csv(SOURCES / "Z/supplement/candidate_errors.csv")
        if r["kind"] == "edit" and r["method"] == "robust"
    }

    z2_metrics = {
        (r["model"], r["method"]): r
        for r in read_csv(SOURCES / "Z2/results/metrics.csv")
        if r["kind"] == "edit"
    }
    z2_paired = {
        (r["model"], r["method"], r["ref"]): r
        for r in read_csv(SOURCES / "Z2/results/paired.csv")
        if r["kind"] == "edit"
    }
    z2_tiers = {
        (r["model"], int(r["truth_present"]), r["tier"]): r
        for r in read_csv(SOURCES / "Z2/results/tiers.csv")
        if r["method"] == "max"
    }

    return {
        "z_metrics": z_metrics,
        "z_paired": z_paired,
        "z_census": z_census,
        "z_cand": z_cand,
        "z2_metrics": z2_metrics,
        "z2_paired": z2_paired,
        "z2_tiers": z2_tiers,
    }


def save_fig(fig: plt.Figure, stem: str, preview_dir: Path | None) -> None:
    svg_path = HERE / f"{stem}.svg"
    fig.savefig(svg_path, metadata={"Date": None})
    if preview_dir is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(preview_dir / f"{stem}.png", dpi=200)
    plt.close(fig)


def build_fig1_contrasts(data: dict, preview_dir: Path | None) -> None:
    """Two-panel forest plot of paired 75%-coverage revision error differences across Z and Z2."""
    fig = plt.figure(figsize=(10.2, 6.4), facecolor="white")

    rows_top = [
        ("Z · Gemma 3 4B", "Primary (Z)", "Z", "gemma", "robust", "same_rank", "equal"),
        ("Z · Qwen3 4B", "Replication", "Z", "qwen", "robust", "same_rank", "equal"),
        ("Z2 · Llama 3.1 8B", "Primary (Z2)", "Z2", "llama", "max", "rank", "equal"),
        ("Z2 · Gemma 3 4B", "Directional", "Z2", "gemma", "max", "rank", "equal"),
        ("Z2 · Qwen3 4B", "Directional", "Z2", "qwen", "max", "rank", "equal"),
    ]

    # Panel A: Fixed deterministic S-V-T outputs (Max-support minus Ranked, and Max-support minus Equal)
    fig.text(
        0.025,
        0.955,
        "A   Fixed deterministic S–V–T outputs: decision-rule and tie-break contrasts (75% revision coverage)",
        fontsize=10.5,
        fontweight="bold",
        color=INK,
        va="center",
    )
    headers_a = [
        (0.025, "Batch · Model", "left"),
        (0.220, "Role", "left"),
        (0.600, "Max-support − Ranked (pp)", "center"),
        (0.975, "Max − Ranked  /  Max − Equal [95% CI]", "right"),
    ]
    for x, title, align in headers_a:
        fig.text(x, 0.912, title, fontsize=8.6, fontweight="bold", color=MUTED, ha=align, va="center")

    ax_a = fig.add_axes([0.335, 0.565, 0.340, 0.320])
    ax_a.set_xlim(-20, 12)
    ax_a.set_ylim(-0.6, 4.6)
    ax_a.set_yticks([])
    ax_a.set_xticks([-20, -15, -10, -5, 0, 5, 10])
    ax_a.tick_params(axis="x", colors=MUTED, labelsize=8.2, length=2, pad=3)
    for spine in ax_a.spines.values():
        spine.set_visible(False)
    ax_a.spines["bottom"].set_visible(True)
    ax_a.spines["bottom"].set_color(RULE)
    for gx in [-20, -15, -10, -5, 5, 10]:
        ax_a.axvline(gx, color=GRID, lw=0.7, zorder=0)
    ax_a.axvline(0, color=INK, lw=1.1, zorder=1)
    ax_a.axhline(2.5, color=RULE, lw=0.8, ls="--", zorder=0)

    for idx, (label_txt, role_txt, batch, model, m_max, m_rank, m_eq) in enumerate(rows_top):
        y = 4 - idx
        paired = data["z_paired"] if batch == "Z" else data["z2_paired"]
        metrics = data["z_metrics"] if batch == "Z" else data["z2_metrics"]

        r_mr = paired[model, m_max, m_rank]
        r_me = paired[model, m_max, m_eq]
        d1, l1, h1 = float(r_mr["delta_pp"]), float(r_mr["low_pp"]), float(r_mr["high_pp"])
        d2, l2, h2 = float(r_me["delta_pp"]), float(r_me["low_pp"]), float(r_me["high_pp"])

        assert isclose(
            (float(metrics[model, m_max]["risk_75"]) - float(metrics[model, m_rank]["risk_75"])) * 100,
            d1,
            abs_tol=1e-6,
        )
        assert isclose(
            (float(metrics[model, m_max]["risk_75"]) - float(metrics[model, m_eq]["risk_75"])) * 100,
            d2,
            abs_tol=1e-6,
        )

        c1 = TEAL if d1 < 0 else VERMILION
        ax_a.hlines(y + 0.13, l1, h1, color=c1, lw=1.7, zorder=3)
        ax_a.vlines([l1, h1], y + 0.04, y + 0.22, color=c1, lw=1.1, zorder=3)
        ax_a.plot(
            d1,
            y + 0.13,
            marker="o" if "Primary" in role_txt else "s",
            markersize=6.0,
            color=c1,
            markeredgecolor="white",
            markeredgewidth=0.7,
            zorder=4,
        )

        ax_a.hlines(y - 0.15, l2, h2, color=SLATE, lw=1.2, ls="-", zorder=2)
        ax_a.vlines([l2, h2], y - 0.23, y - 0.07, color=SLATE, lw=0.9, zorder=2)
        ax_a.plot(
            d2,
            y - 0.15,
            marker="^",
            markersize=4.8,
            color="white",
            markeredgecolor=SLATE,
            markeredgewidth=1.1,
            zorder=3,
        )

        y_fig = 0.565 + 0.320 * (y + 0.6) / 5.2
        fig.text(
            0.025,
            y_fig,
            label_txt,
            fontsize=9.1,
            fontweight="bold" if "Primary" in role_txt else "normal",
            color=INK,
            va="center",
        )
        fig.text(0.220, y_fig, role_txt, fontsize=8.6, color=MUTED, va="center")
        fig.text(
            0.975,
            y_fig + 0.011,
            f"{fmt_signed(d1)} [{fmt_signed(l1)}, {fmt_signed(h1)}]",
            fontsize=8.5,
            fontweight="bold",
            color=c1,
            ha="right",
            va="center",
        )
        fig.text(
            0.975,
            y_fig - 0.013,
            f"tie-break: {fmt_signed(d2)} [{fmt_signed(l2)}, {fmt_signed(h2)}]",
            fontsize=7.9,
            color=SLATE,
            ha="right",
            va="center",
        )

    fig.legend(
        handles=[
            Line2D([0], [0], color=TEAL, marker="o", lw=1.7, markersize=5.5, label="Max-support − Ranked (<0 favors Max-support)"),
            Line2D([0], [0], color=VERMILION, marker="o", lw=1.7, markersize=5.5, label="Max-support − Ranked (>0 favors Ranked)"),
            Line2D([0], [0], color=SLATE, marker="^", markerfacecolor="white", lw=1.2, markersize=5.0, label="Max-support − Equal (compatibility tie-break only)"),
        ],
        loc="upper left",
        bbox_to_anchor=(0.02, 0.535),
        ncol=3,
        frameon=False,
        fontsize=8.0,
    )

    fig.add_artist(Line2D([0.025, 0.975], [0.482, 0.482], color=RULE, lw=0.9))

    # Panel B: End-to-end prompt+rule pipeline shift (Z & Z2) and stochastic prompt mixing (Z2)
    fig.text(
        0.025,
        0.448,
        "B   Prompt-bundle replacement (Z and Z2) and matched-temperature prompt mixing vs. repeated S (Z2 only)",
        fontsize=10.5,
        fontweight="bold",
        color=INK,
        va="center",
    )
    headers_b = [
        (0.025, "Batch · Model", "left"),
        (0.215, "Contrast", "left"),
        (0.560, "Error difference (pp)", "center"),
        (0.975, "Estimate [95% CI]", "right"),
    ]
    for x, title, align in headers_b:
        fig.text(x, 0.407, title, fontsize=8.6, fontweight="bold", color=MUTED, ha=align, va="center")

    rows_bot = [
        ("Z · Gemma 3 4B", "SVT Max − PRT Ranked", "Z", "gemma", "robust", "old_cross"),
        ("Z · Qwen3 4B", "SVT Max − PRT Ranked", "Z", "qwen", "robust", "old_cross"),
        ("Z2 · Llama 3.1 8B", "SVT Max − PRT Ranked", "Z2", "llama", "max", "old_rank"),
        ("Z2 · Gemma 3 4B", "SVT Max − PRT Ranked", "Z2", "gemma", "max", "old_rank"),
        ("Z2 · Qwen3 4B", "SVT Max − PRT Ranked", "Z2", "qwen", "max", "old_rank"),
        ("Z2 · Llama 3.1 8B", "Mixed (S1,V2,T3) − S×3", "Z2", "llama", "mix3_max", "S3_max"),
        ("Z2 · Gemma 3 4B", "Mixed (S1,V2,T3) − S×3", "Z2", "gemma", "mix3_max", "S3_max"),
        ("Z2 · Qwen3 4B", "Mixed (S1,V2,T3) − S×3", "Z2", "qwen", "mix3_max", "S3_max"),
    ]

    ax_b = fig.add_axes([0.385, 0.082, 0.350, 0.305])
    ax_b.set_xlim(-55, 22)
    ax_b.set_ylim(-0.6, 7.6)
    ax_b.set_yticks([])
    ax_b.set_xticks([-50, -40, -30, -20, -10, 0, 10, 20])
    ax_b.tick_params(axis="x", colors=MUTED, labelsize=8.2, length=2, pad=3)
    for spine in ax_b.spines.values():
        spine.set_visible(False)
    ax_b.spines["bottom"].set_visible(True)
    ax_b.spines["bottom"].set_color(RULE)
    for gx in [-50, -40, -30, -20, -10, 10, 20]:
        ax_b.axvline(gx, color=GRID, lw=0.7, zorder=0)
    ax_b.axvline(0, color=INK, lw=1.1, zorder=1)
    ax_b.axhline(2.5, color=RULE, lw=0.8, ls="--", zorder=0)

    for idx, (label_txt, desc_txt, batch, model, m_new, m_ref) in enumerate(rows_bot):
        y = 7 - idx
        paired = data["z_paired"] if batch == "Z" else data["z2_paired"]
        r = paired[model, m_new, m_ref]
        d, lo, hi = float(r["delta_pp"]), float(r["low_pp"]), float(r["high_pp"])
        is_stoch = m_new == "mix3_max"
        c = (BLUISH_GREEN if d < 0 else PURPLE) if is_stoch else (TEAL if d < 0 else VERMILION)
        mk = "D" if is_stoch else "o"
        ax_b.hlines(y, lo, hi, color=c, lw=1.6, zorder=3)
        ax_b.vlines([lo, hi], y - 0.14, y + 0.14, color=c, lw=1.0, zorder=3)
        ax_b.plot(d, y, marker=mk, markersize=5.4, color=c, markeredgecolor="white", markeredgewidth=0.7, zorder=4)

        y_fig = 0.082 + 0.305 * (y + 0.6) / 8.2
        fig.text(0.025, y_fig, label_txt, fontsize=8.7, color=INK, va="center")
        fig.text(0.215, y_fig, desc_txt, fontsize=8.3, color=MUTED, va="center")
        fig.text(
            0.975,
            y_fig,
            f"{fmt_signed(d)} [{fmt_signed(lo)}, {fmt_signed(hi)}]",
            fontsize=8.5,
            fontweight="bold",
            color=c,
            ha="right",
            va="center",
        )

    fig.text(
        0.025,
        0.026,
        "Notes: 64 notice pairs × 36 profiles = 2,304 revision replays per model and batch (1,728 expected answers at 75% coverage).\n"
        "Estimates use unrounded risks; 95% percentile intervals use 10,000 notice-pair bootstrap draws (seed 20261217).",
        fontsize=7.7,
        color=MUTED,
        va="center",
    )
    save_fig(fig, "Fig1_contrasts", preview_dir)


def build_fig2_bundles_sampling(data: dict, preview_dir: Path | None) -> None:
    """Panel A: 2x2 prompt-by-rule factorial across Z and Z2. Panel B: Z2 stochastic sampling curves."""
    fig = plt.figure(figsize=(10.2, 6.2), facecolor="white")

    # Panel A: 2x2 factorial grouped bars across the 5 model-batch combinations
    fig.text(
        0.030,
        0.955,
        "A   Prompt bundle (P–R–T vs. S–V–T) × decision rule (Ranked vs. Max-support) at 75% revision coverage",
        fontsize=10.4,
        fontweight="bold",
        color=INK,
        va="center",
    )
    ax1 = fig.add_axes([0.070, 0.560, 0.895, 0.335])
    groups = [
        ("Z\nGemma 3 4B", "Z", "gemma", ("old_cross", "old_robust", "same_rank", "robust")),
        ("Z\nQwen3 4B", "Z", "qwen", ("old_cross", "old_robust", "same_rank", "robust")),
        ("Z2\nLlama 3.1 8B", "Z2", "llama", ("old_rank", "old_max", "rank", "max")),
        ("Z2\nGemma 3 4B", "Z2", "gemma", ("old_rank", "old_max", "rank", "max")),
        ("Z2\nQwen3 4B", "Z2", "qwen", ("old_rank", "old_max", "rank", "max")),
    ]
    bar_specs = [
        ("P–R–T · Ranked", "white", VERMILION, "//"),
        ("P–R–T · Max-support", VERMILION, VERMILION, ""),
        ("S–V–T · Ranked", "white", TEAL, "\\\\"),
        ("S–V–T · Max-support", TEAL, TEAL, ""),
    ]
    offsets = [-0.27, -0.09, 0.09, 0.27]
    width = 0.165

    ax1.set_xlim(-0.55, 4.55)
    ax1.set_ylim(0, 66)
    ax1.set_xticks(range(len(groups)))
    ax1.set_xticklabels([g[0] for g in groups], fontsize=8.8, color=INK)
    ax1.set_yticks(range(0, 61, 10))
    ax1.set_yticklabels([f"{y}%" for y in range(0, 61, 10)], fontsize=8.4, color=MUTED)
    ax1.set_ylabel("Conditional error (%)", fontsize=8.9, color=INK)
    ax1.grid(axis="y", color=GRID, lw=0.7, zorder=0)
    ax1.set_axisbelow(True)
    for side in ("top", "right"):
        ax1.spines[side].set_visible(False)
    ax1.spines["left"].set_color(RULE)
    ax1.spines["bottom"].set_color(RULE)
    ax1.axvline(1.5, color=RULE, lw=0.9, ls="--", zorder=1)

    for gi, (_, batch, model, keys) in enumerate(groups):
        m_tbl = data["z_metrics"] if batch == "Z" else data["z2_metrics"]
        for bi, key in enumerate(keys):
            val = float(m_tbl[model, key]["risk_75"]) * 100
            _, fc, ec, hatch = bar_specs[bi]
            x = gi + offsets[bi]
            ax1.bar(
                x,
                val,
                width=width,
                facecolor=fc,
                edgecolor=ec,
                hatch=hatch,
                linewidth=1.15,
                zorder=3,
            )
            ax1.text(
                x,
                val + 1.0,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=6.9,
                color=INK,
            )

    ax1.legend(
        handles=[
            Patch(facecolor=fc, edgecolor=ec, hatch=ht, linewidth=1.15, label=lbl)
            for lbl, fc, ec, ht in bar_specs
        ],
        loc="upper right",
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor=GRID,
        fontsize=8.1,
    )

    # Panel B: Z2 stochastic sampling trajectories (k = 1, 2, 3 calls at temp=0.6, cap=110, Max-support)
    fig.text(
        0.030,
        0.455,
        "B   Z2 stochastic prefixes (temperature 0.6, 110-token cap, Max-support): single-prompt repetition vs. mixed S1–V2–T3",
        fontsize=10.4,
        fontweight="bold",
        color=INK,
        va="center",
    )
    z2_models = [
        ("llama", "Llama 3.1 8B (V: 1.56% max cov, NA @75%)"),
        ("gemma", "Gemma 3 4B (V: 68.75% max cov, NA @75%)"),
        ("qwen", "Qwen3 4B (all arms reach 75% cov)"),
    ]
    seq_specs = [
        ("S", "S repeated (S1..Sk)", TEAL, "o", "-"),
        ("T", "T repeated (T1..Tk)", VERMILION, "s", "--"),
        ("V", "V repeated (V1..Vk)", AMBER, "^", ":"),
        ("mix", "Mixed (S1, V2, T3)", BLUISH_GREEN, "D", "-"),
    ]

    for pi, (m_code, m_title) in enumerate(z2_models):
        left = 0.070 + pi * 0.310
        ax = fig.add_axes([left, 0.105, 0.268, 0.290])
        ax.set_xlim(0.80, 3.52)
        ax.set_ylim(0, 52)
        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels(["1 call", "2 calls", "3 calls"], fontsize=8.3, color=INK)
        if pi == 0:
            ax.set_yticks(range(0, 51, 10))
            ax.set_yticklabels([f"{y}%" for y in range(0, 51, 10)], fontsize=8.3, color=MUTED)
            ax.set_ylabel("Conditional error (%)", fontsize=8.9, color=INK)
        else:
            ax.set_yticks(range(0, 51, 10))
            ax.set_yticklabels([])
        ax.grid(axis="y", color=GRID, lw=0.7, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.spines["left"].set_color(RULE)
        ax.spines["bottom"].set_color(RULE)
        ax.set_title(m_title, fontsize=8.3, fontweight="bold", color=INK, pad=6)

        end_labels: list[tuple[float, str, str]] = []
        for prefix, lbl, col, mk, ls in seq_specs:
            xs, ys = [], []
            for k in (1, 2, 3):
                cell = data["z2_metrics"][m_code, f"{prefix}{k}_max"]["risk_75"]
                if cell:
                    xs.append(k)
                    ys.append(float(cell) * 100)
            if xs:
                ax.plot(
                    xs,
                    ys,
                    color=col,
                    marker=mk,
                    linestyle=ls,
                    lw=1.7,
                    markersize=5.4,
                    markeredgecolor="white",
                    markeredgewidth=0.6,
                    label=lbl,
                    zorder=3,
                )
                end_labels.append((ys[-1], f"{ys[-1]:.2f}%", col))
        # De-collide closely spaced right-hand endpoint labels
        end_labels.sort(key=lambda item: item[0])
        adjusted: list[float] = []
        for y_raw, _, _ in end_labels:
            y_pos = y_raw
            if adjusted and y_pos - adjusted[-1] < 3.2:
                adjusted[-1] -= 0.9
                y_pos = adjusted[-1] + 3.2
            adjusted.append(y_pos)
        for (_, txt_lbl, col), y_pos in zip(end_labels, adjusted):
            ax.text(3.08, y_pos, txt_lbl, fontsize=7.3, color=col, va="center")
        if pi == 2:
            ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.3)

    fig.text(
        0.030,
        0.028,
        "Notes: Panel A separates Batch Z (left) and Batch Z2 (right) with a vertical dashed rule; T is shared across P–R–T and S–V–T within each run.\n"
        "In Panel B, omitted V curves on Llama (1.56% max coverage) and Gemma (68.75% max coverage) indicate unattainable 75% coverage (NA), never zero error.",
        fontsize=7.7,
        color=MUTED,
        va="center",
    )
    save_fig(fig, "Fig2_bundles_sampling", preview_dir)


def build_fig3_failure_anatomy(data: dict, preview_dir: Path | None) -> None:
    """Panel A: Violation rates across the 4 issued-schedule cells (Table C).
    Panel B: Post hoc expected error composition inside the selected 75% prefix (Table D).
    """
    fig = plt.figure(figsize=(10.2, 4.5), facecolor="white")

    runs = [
        ("Z · Gemma 3 4B", "Z", "gemma"),
        ("Z · Qwen3 4B", "Z", "qwen"),
        ("Z2 · Llama 3.1 8B", "Z2", "llama"),
        ("Z2 · Gemma 3 4B", "Z2", "gemma"),
        ("Z2 · Qwen3 4B", "Z2", "qwen"),
    ]

    # Panel A: Violation % among issued schedules over all 2,304 revision replays
    ax1 = fig.add_axes([0.068, 0.215, 0.480, 0.650])
    cell_defs = [
        ("Present, full", True, "full_support", BLUISH_GREEN, ""),
        ("Present, partial", True, "partial_support", AMBER, "//"),
        ("Absent, full", False, "full_support", VERMILION, ""),
        ("Absent, partial", False, "partial_support", PURPLE, "\\\\"),
    ]
    offsets = [-0.27, -0.09, 0.09, 0.27]
    w = 0.165

    short_labels = ["Z\nGemma 3", "Z\nQwen3", "Z2\nLlama 3.1", "Z2\nGemma 3", "Z2\nQwen3"]
    ax1.set_xlim(-0.55, 4.55)
    ax1.set_ylim(0, 74)
    ax1.set_xticks(range(len(runs)))
    ax1.set_xticklabels(short_labels, fontsize=8.0, color=INK)
    ax1.set_yticks(range(0, 61, 10))
    ax1.set_yticklabels([f"{y}%" for y in range(0, 61, 10)], fontsize=8.2, color=MUTED)
    ax1.set_ylabel("Outage violation rate among issued schedules (%)", fontsize=8.5, color=INK)
    ax1.set_title(
        "A   All issued schedules across 2,304 revision replays (Table 7)",
        fontsize=9.5,
        fontweight="bold",
        color=INK,
        loc="left",
        pad=8,
    )
    ax1.grid(axis="y", color=GRID, lw=0.7, zorder=0)
    ax1.set_axisbelow(True)
    for side in ("top", "right"):
        ax1.spines[side].set_visible(False)
    ax1.spines["left"].set_color(RULE)
    ax1.spines["bottom"].set_color(RULE)
    ax1.axvline(1.5, color=RULE, lw=0.8, ls="--")

    for ri, (_, batch, model) in enumerate(runs):
        for ci, (lbl, pres, tier, col, ht) in enumerate(cell_defs):
            if batch == "Z":
                row = data["z_census"][model, "within" if pres else "outside", tier]
                v, n = int(row["violation"]), int(row["n"])
            else:
                row = data["z2_tiers"][model, int(pres), tier]
                v, n = int(row["violation"]), int(row["replays"])
            rate = 100.0 * v / n
            x = ri + offsets[ci]
            ax1.bar(x, rate, width=w, facecolor=col, edgecolor=INK, hatch=ht, linewidth=0.7, zorder=3)
            ax1.text(x, rate + 1.0, f"{rate:.0f}", ha="center", va="bottom", fontsize=7.0, color=INK)

    ax1.legend(
        handles=[Patch(facecolor=col, edgecolor=INK, hatch=ht, linewidth=0.7, label=lbl) for lbl, _, _, col, ht in cell_defs],
        loc="upper right",
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor=GRID,
        fontsize=7.5,
    )

    # Panel B: Stacked expected errors in the selected 75% revision prefix (1,728 expected answers)
    ax2 = fig.add_axes([0.620, 0.215, 0.355, 0.650])
    ax2.set_xlim(-0.58, 4.58)
    ax2.set_ylim(0, 500)
    ax2.set_xticks(range(len(runs)))
    ax2.set_xticklabels(short_labels, fontsize=7.8, color=INK)
    ax2.set_yticks(range(0, 451, 100))
    ax2.tick_params(axis="y", labelsize=8.2, colors=MUTED)
    ax2.set_ylabel("Expected errors in 1,728 selected answers", fontsize=8.5, color=INK)
    ax2.set_title(
        "B   Selected 75% prefix error source (Table 8)",
        fontsize=9.5,
        fontweight="bold",
        color=INK,
        loc="left",
        pad=8,
    )
    ax2.grid(axis="y", color=GRID, lw=0.7, zorder=0)
    ax2.set_axisbelow(True)
    for side in ("top", "right"):
        ax2.spines[side].set_visible(False)
    ax2.spines["left"].set_color(RULE)
    ax2.spines["bottom"].set_color(RULE)
    ax2.axvline(1.5, color=RULE, lw=0.8, ls="--")

    for ri, (_, batch, model) in enumerate(runs):
        if batch == "Z":
            r0, r1 = data["z_cand"][model, 0], data["z_cand"][model, 1]
            e_abs = float(r0["viol"]) + float(r0["false"])
            e_pres = float(r1["viol"]) + float(r1["false"])
        else:
            e_abs = sum(
                float(data["z2_tiers"][model, 0, t]["errors_in_prefix"])
                for t in ("all_no_plan", "full_support", "partial_support")
            )
            e_pres = sum(
                float(data["z2_tiers"][model, 1, t]["errors_in_prefix"])
                for t in ("all_no_plan", "full_support", "partial_support")
            )
        tot = e_abs + e_pres
        share = 100.0 * e_abs / tot
        ax2.bar(ri, e_abs, width=0.46, facecolor=VERMILION, edgecolor=INK, linewidth=0.8, zorder=3, label="Reference absent" if ri == 0 else "")
        ax2.bar(ri, e_pres, bottom=e_abs, width=0.46, facecolor=AMBER, hatch="//", edgecolor=INK, linewidth=0.8, zorder=3, label="Reference present (partial)" if ri == 0 else "")
        ax2.text(ri, tot + 8, f"{tot:.1f}\n({share:.1f}%)", ha="center", va="bottom", fontsize=7.0, color=INK)

    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.4)

    fig.text(
        0.030,
        0.042,
        "Notes: Deterministic S–V–T with Max-support. Panel A: Present + full support has 0% violations (0 / 4,877 issued schedules combined) by definition;\n"
        "integer labels above bars show rounded violation percentages. Panel B: parenthesized values give the post hoc absent-reference share of selected errors.",
        fontsize=7.5,
        color=MUTED,
        va="center",
    )
    save_fig(fig, "Fig3_failure_anatomy", preview_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview-dir", type=Path, default=None, help="Optional directory outside return/ for raster inspection PNGs")
    args = parser.parse_args()

    data = load_data()
    with mpl.rc_context({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "svg.fonttype": "path",
        "svg.hashsalt": "PAMR-v05-Z2-20261217",
        "axes.unicode_minus": True,
        "savefig.facecolor": "white",
        "savefig.bbox": None,
    }):
        build_fig1_contrasts(data, args.preview_dir)
        build_fig2_bundles_sampling(data, args.preview_dir)
        build_fig3_failure_anatomy(data, args.preview_dir)
    print("Generated Fig1_contrasts.svg, Fig2_bundles_sampling.svg, and Fig3_failure_anatomy.svg.")


if __name__ == "__main__":
    main()
