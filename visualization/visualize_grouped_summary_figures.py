import argparse
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from visualize_grouped_subs_analysis import (
    BIRADS_LABELS,
    CONSISTENCY_LABEL_MAP,
    GROUP_DOCTORS,
    GROUP_NAME_EN,
    GROUP_NAME_ZH,
    MODES,
    _bootstrap_consistency_ci,
    _calc_consistency_metrics,
    _paired_perm_metric_p,
    bootstrap_auc_ci,
    bootstrap_mean_ci,
    build_roc,
    build_truth_table,
    diagnosis_to_binary,
    format_p_value,
    get_reader_display_name,
    analyze_subjective_scores_by_group,
    analyze_time_by_group,
    load_analysis_table,
    metrics_binary,
    metrics_birads,
    normalize_birads,
    permutation_auc_paired,
    permutation_auc_unpaired,
    permutation_paired_diff,
    read_csv_fallback,
    significance_stars,
)


NATURE_COLORS = {
    "blue": "#4878CF",
    "red": "#D65F5F",
    "green": "#6ACC65",
    "orange": "#EE854A",
    "purple": "#956CB4",
    "teal": "#82C6E2",
    "brown": "#D5BB67",
    "gray": "#8C8C8C",
    "cb_blue": "#0072B2",
    "cb_orange": "#E69F00",
}
GROUP_COLORS = {
    "high": NATURE_COLORS["cb_blue"],
    "low": NATURE_COLORS["cb_orange"],
    "primary": NATURE_COLORS["purple"],
    "overall": NATURE_COLORS["gray"],
}
MODE_COLORS = {
    "independent": NATURE_COLORS["cb_orange"],
    "assisted": NATURE_COLORS["cb_blue"],
}
BIRADS_SCORE_LABEL = "BI-RADS score"
SUMMARY_SCOPE_NAME_EN = {
    "high": "Senior Group",
    "low": "Junior Group",
    "primary": "Primary Group",
    "overall": "Overall",
}
DISPLAY_MODE_COLORS = {
    "independent": "#C9C6F3",
    "assisted": "#9BD4D0",
}
ROC_LEGEND_FONTSIZE = 8


def get_consistency_focus_doctors() -> list[str]:
    return GROUP_DOCTORS["low"] + GROUP_DOCTORS["primary"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate separate grouped BI-RADS ROC figures, significance tables, diagnosis metrics, and 4A/4B bar charts."
    )
    parser.add_argument("--subs-dir", type=Path, default=Path("subs"))
    parser.add_argument("--questionnaire", type=Path, default=Path("questionnaire.xlsx"))
    parser.add_argument(
        "--model-birads-csv",
        type=Path,
        default=Path("llm_results") / "BUS-CoTD_BIRADS.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("analysis_grouped_summary_figures_v2"),
    )
    # Keep defaults moderate so the full pipeline finishes reliably in interactive runs.
    # For final manuscript-grade estimates, users can pass larger values such as 500 or 1000.
    parser.add_argument("--bootstrap-n", type=int, default=100)
    parser.add_argument("--permute-n", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def setup_nature_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif", "Microsoft YaHei"],
            "font.sans-serif": ["Times New Roman", "Arial", "Microsoft YaHei", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "axes.linewidth": 0.8,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "savefig.dpi": 600,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "figure.dpi": 300,
        }
    )
    sns.set_theme(style="white")


def style_axis(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.grid(False)


def save_figure(fig: plt.Figure, output_base: Path) -> None:
    output_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_base.with_suffix(".png"), dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(output_base.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def format_auc_text(auc_val: float, ci_low: float, ci_high: float) -> str:
    if pd.isna(auc_val):
        return "AUC=NA"
    if pd.notna(ci_low) and pd.notna(ci_high):
        return f"AUC={auc_val:.3f} (95% CI {ci_low:.3f}-{ci_high:.3f})"
    return f"AUC={auc_val:.3f}"


def resolve_model_csv(model_csv_path: Path) -> Path:
    candidates = [
        model_csv_path,
        Path("llm_results") / "BUS-CoTD_BIRADS.csv",
        Path("BUS-CoTD_BIRADS.csv"),
        Path("llm_results") / "InternVL3_BIRADS.csv",
        Path("InternVL3_BIRADS.csv"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"未找到模型 BI-RADS CSV: {model_csv_path}")


def birads_score(value: object) -> Optional[float]:
    mapping = {"3": 1.0, "4A": 2.0, "4B": 3.0, "4C": 4.0, "5": 5.0}
    if pd.isna(value):
        return pd.NA
    return mapping.get(str(value).strip().upper(), pd.NA)


def build_scope_tables(df: pd.DataFrame) -> list[tuple[str, str, pd.DataFrame]]:
    scopes: list[tuple[str, str, pd.DataFrame]] = []
    for group_key in GROUP_DOCTORS:
        scopes.append((group_key, GROUP_NAME_EN[group_key], df[df["group"] == group_key].copy()))
    scopes.append(("overall", "Overall", df.copy()))
    return scopes


def load_model_predictions(model_csv_path: Path, truth_df: pd.DataFrame) -> pd.DataFrame:
    model_df = read_csv_fallback(model_csv_path)
    required = {"id", "predict"}
    if not required.issubset(model_df.columns):
        raise ValueError("模型 CSV 必须包含 id 和 predict 列。")
    model_df = model_df.copy()
    model_df["id"] = pd.to_numeric(model_df["id"], errors="coerce").astype("Int64")
    model_df["model_birads_std"] = model_df["predict"].apply(normalize_birads)
    model_df["model_birads_score"] = model_df["model_birads_std"].apply(birads_score)
    model_df = model_df.merge(truth_df[["id", "truth_diagnosis"]], on="id", how="left")
    return model_df[["id", "truth_diagnosis", "model_birads_std", "model_birads_score"]].copy()


def compute_curve(y_true: pd.Series, y_score: pd.Series, n_bootstrap: int, seed: int) -> dict:
    fpr, tpr, auc_val, n_used = build_roc(y_true, y_score)
    auc_val, ci_low, ci_high, _ = bootstrap_auc_ci(y_true, y_score, n_bootstrap=n_bootstrap, seed=seed)
    return {
        "fpr": fpr,
        "tpr": tpr,
        "auc": auc_val,
        "auc_ci_low": ci_low,
        "auc_ci_high": ci_high,
        "n_used": n_used,
    }


def curve_to_points_df(curves: list[dict], context: dict) -> pd.DataFrame:
    rows = []
    for curve in curves:
        for fpr_val, tpr_val in zip(curve["fpr"], curve["tpr"]):
            rows.append(
                {
                    **context,
                    "source": curve["source"],
                    "label": curve["label"],
                    "auc": curve["auc"],
                    "auc_ci_low": curve["auc_ci_low"],
                    "auc_ci_high": curve["auc_ci_high"],
                    "n_used": curve["n_used"],
                    "fpr": float(fpr_val),
                    "tpr": float(tpr_val),
                }
            )
    return pd.DataFrame(rows)


def get_summary_scope_name(scope_key: str) -> str:
    return SUMMARY_SCOPE_NAME_EN.get(scope_key, GROUP_NAME_EN.get(scope_key, scope_key))


def plot_two_curve_roc(
    curves: list[dict],
    title: str,
    output_base: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(4.7, 4.2))
    for curve in curves:
        label = f"{curve['label']}: {format_auc_text(curve['auc'], curve['auc_ci_low'], curve['auc_ci_high'])}"
        ax.plot(curve["fpr"], curve["tpr"], lw=1.8, color=curve["color"], label=label)
    ax.plot([0, 1], [0, 1], linestyle="--", color="black", lw=0.9, label="_nolegend_")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    style_axis(ax)
    ax.legend(
        loc="lower right",
        frameon=False,
        fontsize=ROC_LEGEND_FONTSIZE,
        handlelength=2.4,
        labelspacing=0.55,
    )
    fig.tight_layout()
    save_figure(fig, output_base)


def plot_grouped_mode_roc(
    curves: list[dict],
    title: str,
    output_base: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(5.1, 4.5))
    for curve in curves:
        label = f"{curve['label']}: {format_auc_text(curve['auc'], curve['auc_ci_low'], curve['auc_ci_high'])}"
        ax.plot(curve["fpr"], curve["tpr"], lw=1.8, color=curve["color"], label=label)
    ax.plot([0, 1], [0, 1], linestyle="--", color="black", lw=0.9, label="_nolegend_")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    style_axis(ax)
    ax.legend(
        loc="lower right",
        frameon=False,
        fontsize=ROC_LEGEND_FONTSIZE,
        handlelength=2.4,
        labelspacing=0.55,
    )
    fig.tight_layout()
    save_figure(fig, output_base)


def plot_time_summary_figures(
    doctor_time_df: pd.DataFrame,
    paired_test_df: pd.DataFrame,
    output_dir: Path,
) -> None:
    if doctor_time_df.empty:
        return
    order_scope = ["high", "low", "primary", "overall"]
    plot_df = doctor_time_df[["scope", "doctor_id", "mode", "mean_time_seconds"]].dropna().copy()
    plot_df = plot_df[plot_df["mode"].isin(MODES)].copy()
    mode_offsets = {"independent": -0.22, "assisted": 0.22}
    mode_colors = DISPLAY_MODE_COLORS.copy()
    p_lookup = {
        row["scope"]: format_p_value(float(row["paired_t_test_p_value"])) if pd.notna(row["paired_t_test_p_value"]) else "p=NA"
        for _, row in paired_test_df.iterrows()
    }
    rng = np.random.default_rng(42)

    for scope_key in order_scope:
        scope_df = plot_df[plot_df["scope"] == scope_key].copy()
        if scope_df.empty:
            continue
        fig, ax = plt.subplots(figsize=(3.6, 4.2))
        ymax = 0.0
        center = 0.0

        for mode in MODES:
            values = (
                pd.to_numeric(scope_df.loc[scope_df["mode"] == mode, "mean_time_seconds"], errors="coerce")
                .dropna()
                .to_numpy(dtype=float)
            )
            if values.size == 0:
                continue
            pos = center + mode_offsets[mode]
            bp = ax.boxplot(
                [values],
                positions=[pos],
                widths=0.32,
                patch_artist=True,
                showfliers=False,
                manage_ticks=False,
            )
            for patch in bp["boxes"]:
                patch.set(facecolor=mode_colors[mode], edgecolor="black", linewidth=0.8)
            for key in ["whiskers", "caps", "medians"]:
                for artist in bp[key]:
                    artist.set(color="black", linewidth=0.8)
            jitter = rng.normal(0.0, 0.025, size=values.size)
            ax.scatter(
                np.full(values.size, pos) + jitter,
                values,
                color="dimgray",
                edgecolor="black",
                linewidth=0.3,
                s=18,
                alpha=0.9,
                zorder=3,
            )
            ymax = max(ymax, float(np.nanmax(values)))

        line_y = ymax * 1.05 if ymax > 0 else 0.8
        text_y = ymax * 1.10 if ymax > 0 else 1.0
        x_left = center + mode_offsets["independent"]
        x_right = center + mode_offsets["assisted"]
        ax.plot([x_left, x_left, x_right, x_right], [line_y * 0.985, line_y, line_y, line_y * 0.985], color="black", lw=0.8)
        ax.text(center, text_y, p_lookup.get(scope_key, "p=NA"), ha="center", va="bottom", fontsize=7)

        ax.set_xticks([center + mode_offsets["independent"], center + mode_offsets["assisted"]])
        ax.set_xticklabels(["Independent", "Assisted"], rotation=12, ha="right")
        ax.set_ylabel("Mean time per reader (seconds)")
        ax.set_title(f"{get_summary_scope_name(scope_key)} Reading Time")
        ax.set_xlim(-0.55, 0.55)
        ax.set_ylim(0, max(1.0, text_y * 1.10))
        style_axis(ax)
        handles = [
            plt.Line2D([0], [0], marker="s", linestyle="", markerfacecolor=mode_colors["independent"], markeredgecolor="black", label="Independent"),
            plt.Line2D([0], [0], marker="s", linestyle="", markerfacecolor=mode_colors["assisted"], markeredgecolor="black", label="Assisted"),
        ]
        ax.legend(handles=handles, loc="upper right", frameon=False, fontsize=6)
        fig.tight_layout()
        save_figure(fig, output_dir / f"{scope_key}_reading_time")


def plot_subjective_score_summary_figures(long_df: pd.DataFrame, output_dir: Path) -> None:
    if long_df.empty:
        return
    color_map = {5: "#9cc3e7", 4: "#cfe2f3", 3: "#d9f2d0", 2: "#ffe0b2", 1: "#ffccbc"}
    legend_map = {
        5: "Strongly agree (5)",
        4: "Agree (4)",
        3: "Neutral (3)",
        2: "Disagree (2)",
        1: "Strongly disagree (1)",
    }
    order_scope = ["high", "low", "primary", "overall"]
    for scope_key in order_scope:
        sdf = long_df[long_df["scope"] == scope_key].copy()
        if sdf.empty:
            continue
        pivot_df = (
            sdf.pivot_table(index=["question_key", "question_text"], columns="score", values="percentage", fill_value=0.0)
            .reset_index()
        )
        ordered_keys = ["q1", "q2", "q3", "q4", "q5"]
        pivot_df = (
            pivot_df.set_index("question_key")
            .reindex([k for k in ordered_keys if k in set(pivot_df["question_key"].tolist())])
            .reset_index()
        )
        if pivot_df.empty:
            continue
        fig, ax = plt.subplots(figsize=(5.8, 3.9))
        left = np.zeros(len(pivot_df))
        for score in [5, 4, 3, 2, 1]:
            values = pivot_df[score].to_numpy(dtype=float) if score in pivot_df.columns else np.zeros(len(pivot_df))
            ax.barh(
                np.arange(len(pivot_df)),
                values,
                left=left,
                color=color_map[score],
                edgecolor="white",
                linewidth=0.5,
                label=legend_map[score],
            )
            left += values
        ax.set_xlim(0, 100)
        ax.set_title(f"{get_summary_scope_name(scope_key)} Subjective Scores (Assisted)")
        ax.set_yticks(np.arange(len(pivot_df)))
        ax.set_yticklabels(pivot_df["question_text"].tolist())
        ax.set_xlabel("Percentage (%)")
        ax.set_ylabel("Question")
        ax.invert_yaxis()
        style_axis(ax)
        handles = [
            plt.Rectangle((0, 0), 1, 1, facecolor=color_map[score], edgecolor="white", linewidth=0.5, label=legend_map[score])
            for score in [5, 4, 3, 2, 1]
        ]
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=5, frameon=False, fontsize=5.5)
        fig.tight_layout()
        save_figure(fig, output_dir / f"{scope_key}_subjective_scores_assisted")


def export_mode_vs_model_figures(
    df: pd.DataFrame,
    model_df: pd.DataFrame,
    out_dir: Path,
    n_bootstrap: int,
    n_permute: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    summary_rows = []
    sig_rows = []
    point_frames = []

    model_truth = diagnosis_to_binary(model_df["truth_diagnosis"])
    model_score = pd.to_numeric(model_df["model_birads_score"], errors="coerce")
    model_curve_stats = compute_curve(model_truth, model_score, n_bootstrap=n_bootstrap, seed=seed)
    group_order = ["high", "low", "primary"]
    group_pairs = [("low", "high"), ("primary", "high")]
    for mode in MODES:
        mode_out_dir = out_dir / "mode_grouped_vs_model"
        curves = []
        mode_group_data: dict[str, dict] = {}
        for group_key in group_order:
            scope_name = GROUP_NAME_EN[group_key]
            sdf = df[(df["group"] == group_key) & (df["mode"] == mode)].copy()
            if sdf.empty:
                continue
            y_true = diagnosis_to_binary(sdf["truth_diagnosis"])
            y_score = pd.to_numeric(sdf["birads_score"], errors="coerce")
            doctor_curve = compute_curve(y_true, y_score, n_bootstrap=n_bootstrap, seed=seed)
            diff_model, p_value_model, n_group, n_model = permutation_auc_unpaired(
                y_true,
                y_score,
                model_truth,
                model_score,
                n_permute=n_permute,
                seed=seed,
            )
            curve = {
                **doctor_curve,
                "source": f"{group_key}_{mode}",
                "label": scope_name,
                "color": GROUP_COLORS.get(group_key, NATURE_COLORS["gray"]),
            }
            curves.append(curve)
            mode_group_data[group_key] = {
                "y_true": y_true,
                "y_score": y_score,
                "curve": curve,
                "n_group": n_group,
                "diff_model": diff_model,
                "p_value_model": p_value_model,
            }
            summary_rows.append(
                {
                    "comparison_family": "mode_grouped_vs_model",
                    "mode": mode,
                    "scope": group_key,
                    "scope_name": scope_name,
                    "source": group_key,
                    "auc": doctor_curve["auc"],
                    "auc_ci_low": doctor_curve["auc_ci_low"],
                    "auc_ci_high": doctor_curve["auc_ci_high"],
                    "n_used": doctor_curve["n_used"],
                },
            )
            sig_rows.append(
                {
                    "comparison_family": "mode_grouped_vs_model",
                    "test_level": "sample_level",
                    "test": "unpaired_permutation_auc",
                    "mode": mode,
                    "scope": group_key,
                    "scope_name": scope_name,
                    "comparison": f"{group_key}_vs_model",
                    "group_a": group_key,
                    "group_b": "model",
                    "auc_diff_a_minus_b": diff_model,
                    "p_value": p_value_model,
                    "n_group_a": n_group,
                    "n_group_b": n_model,
                }
            )

        for g1, g2 in group_pairs:
            if g1 not in mode_group_data or g2 not in mode_group_data:
                continue
            g1_df = df[(df["group"] == g1) & (df["mode"] == mode)].copy()
            g2_df = df[(df["group"] == g2) & (df["mode"] == mode)].copy()
            diff, p_value, n1, n2 = permutation_auc_unpaired(
                diagnosis_to_binary(g1_df["truth_diagnosis"]),
                pd.to_numeric(g1_df["birads_score"], errors="coerce"),
                diagnosis_to_binary(g2_df["truth_diagnosis"]),
                pd.to_numeric(g2_df["birads_score"], errors="coerce"),
                n_permute=n_permute,
                seed=seed,
            )
            sig_rows.append(
                {
                    "comparison_family": "mode_grouped_vs_model",
                    "test_level": "sample_level",
                    "test": "unpaired_permutation_auc",
                    "mode": mode,
                    "scope": f"{g1}_vs_{g2}",
                    "scope_name": f"{GROUP_NAME_EN[g1]} vs {GROUP_NAME_EN[g2]}",
                    "comparison": f"{g1}_vs_{g2}",
                    "group_a": g1,
                    "group_b": g2,
                    "auc_diff_a_minus_b": diff,
                    "p_value": p_value,
                    "n_group_a": n1,
                    "n_group_b": n2,
                }
            )

        if not mode_group_data:
            continue

        mode_curves = curves + [
            {
                **model_curve_stats,
                "source": "model",
                "label": "BUS-CoTD",
                "color": NATURE_COLORS["red"],
            }
        ]
        point_frames.append(
            curve_to_points_df(mode_curves, {"comparison_family": "mode_grouped_vs_model", "mode": mode, "scope": "combined"})
        )
        summary_rows.append(
            {
                "comparison_family": "mode_grouped_vs_model",
                "mode": mode,
                "scope": "combined",
                "scope_name": "Combined groups",
                "source": "model",
                "auc": model_curve_stats["auc"],
                "auc_ci_low": model_curve_stats["auc_ci_low"],
                "auc_ci_high": model_curve_stats["auc_ci_high"],
                "n_used": model_curve_stats["n_used"],
            }
        )

        output_base = mode_out_dir / f"grouped_birads_roc_{mode}"
        plot_grouped_mode_roc(
            curves=mode_curves,
            title=f"BI-RADS ROC ({mode.capitalize()})",
            output_base=output_base,
        )

    summary_df = pd.DataFrame(summary_rows)
    sig_df = pd.DataFrame(sig_rows)
    points_df = pd.concat(point_frames, ignore_index=True) if point_frames else pd.DataFrame()
    return summary_df, sig_df, points_df


def export_independent_vs_assisted_figures(
    df: pd.DataFrame,
    out_dir: Path,
    n_bootstrap: int,
    n_permute: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    summary_rows = []
    sig_rows = []
    point_frames = []
    compare_out_dir = out_dir / "independent_vs_assisted"
    scope_tables = build_scope_tables(df)
    for doctor_id in sorted(df["doctor_id"].dropna().unique().tolist()):
        doctor_df = df[df["doctor_id"] == doctor_id].copy()
        if doctor_df.empty:
            continue
        scope_tables.append((doctor_id, get_reader_display_name(doctor_id), doctor_df))

    for scope_key, scope_name, scope_df in scope_tables:
        ind_df = scope_df[scope_df["mode"] == "independent"][["doctor_id", "id", "truth_diagnosis", "birads_score"]].copy()
        ast_df = scope_df[scope_df["mode"] == "assisted"][["doctor_id", "id", "truth_diagnosis", "birads_score"]].copy()
        if ind_df.empty or ast_df.empty:
            continue
        ind_truth = diagnosis_to_binary(ind_df["truth_diagnosis"])
        ind_score = pd.to_numeric(ind_df["birads_score"], errors="coerce")
        ast_truth = diagnosis_to_binary(ast_df["truth_diagnosis"])
        ast_score = pd.to_numeric(ast_df["birads_score"], errors="coerce")
        ind_curve = compute_curve(ind_truth, ind_score, n_bootstrap=n_bootstrap, seed=seed)
        ast_curve = compute_curve(ast_truth, ast_score, n_bootstrap=n_bootstrap, seed=seed)
        merged = ind_df.merge(ast_df, on=["doctor_id", "id"], how="inner", suffixes=("_ind", "_ast"))
        diff, p_value, n_used = permutation_auc_paired(
            diagnosis_to_binary(merged["truth_diagnosis_ind"]),
            pd.to_numeric(merged["birads_score_ind"], errors="coerce"),
            pd.to_numeric(merged["birads_score_ast"], errors="coerce"),
            n_permute=n_permute,
            seed=seed,
        )
        curves = [
            {
                **ind_curve,
                "source": "independent",
                "label": "Independent",
                "color": MODE_COLORS["independent"],
            },
            {
                **ast_curve,
                "source": "assisted",
                "label": "Assisted",
                "color": MODE_COLORS["assisted"],
            },
        ]
        point_frames.append(
            curve_to_points_df(curves, {"comparison_family": "independent_vs_assisted", "mode": "paired", "scope": scope_key})
        )
        plot_two_curve_roc(
            curves=curves,
            title=f"{scope_name} BI-RADS ROC (Independent vs Assisted)",
            output_base=compare_out_dir / f"{scope_key}_birads_roc_independent_vs_assisted",
        )
        summary_rows.extend(
            [
                {
                    "comparison_family": "independent_vs_assisted",
                    "scope": scope_key,
                    "scope_name": scope_name,
                    "source": "independent",
                    "auc": ind_curve["auc"],
                    "auc_ci_low": ind_curve["auc_ci_low"],
                    "auc_ci_high": ind_curve["auc_ci_high"],
                    "n_used": ind_curve["n_used"],
                },
                {
                    "comparison_family": "independent_vs_assisted",
                    "scope": scope_key,
                    "scope_name": scope_name,
                    "source": "assisted",
                    "auc": ast_curve["auc"],
                    "auc_ci_low": ast_curve["auc_ci_low"],
                    "auc_ci_high": ast_curve["auc_ci_high"],
                    "n_used": ast_curve["n_used"],
                },
            ]
        )
        sig_rows.append(
            {
                "comparison_family": "independent_vs_assisted",
                "test_level": "sample_level",
                "test": "paired_permutation_auc",
                "scope": scope_key,
                "scope_name": scope_name,
                "comparison": "assisted_minus_independent",
                "auc_diff_assisted_minus_independent": diff,
                "p_value": p_value,
                "n_paired": n_used,
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    sig_df = pd.DataFrame(sig_rows)
    points_df = pd.concat(point_frames, ignore_index=True) if point_frames else pd.DataFrame()
    return summary_df, sig_df, points_df


def compute_performance_metrics(
    df: pd.DataFrame,
    n_bootstrap: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    doctor_rows = []
    summary_rows = []
    metric_keys = [
        "accuracy",
        "precision",
        "balanced_accuracy",
        "f1_score",
        "specificity",
        "sensitivity",
        "kappa",
        "weighted_kappa",
        "auc",
    ]

    for scope_key, scope_name, scope_df in build_scope_tables(df):
        for mode in MODES:
            mode_df = scope_df[scope_df["mode"] == mode].copy()
            if mode_df.empty:
                continue
            task_doctor_rows = {task: [] for task in ["diagnosis", "birads"]}
            doctor_ids = sorted(mode_df["doctor_id"].dropna().unique().tolist())
            for doctor_id in doctor_ids:
                ddf = mode_df[mode_df["doctor_id"] == doctor_id].copy()
                if ddf.empty:
                    continue
                y_true_diag = diagnosis_to_binary(ddf["truth_diagnosis"])
                y_pred_diag = diagnosis_to_binary(ddf["diagnosis_std"])
                diag_metrics = metrics_binary(y_true_diag, y_pred_diag)
                _, _, diag_auc, _ = build_roc(y_true_diag, y_pred_diag)
                diag_row = {
                    "scope": scope_key,
                    "scope_name": scope_name,
                    "mode": mode,
                    "doctor_id": doctor_id,
                    "task": "diagnosis",
                    **diag_metrics,
                    "auc": diag_auc,
                }
                doctor_rows.append(diag_row)
                task_doctor_rows["diagnosis"].append(diag_row)

                birads_metrics = metrics_birads(ddf["truth_birads_std"], ddf["birads_std"])
                _, _, birads_auc, _ = build_roc(y_true_diag, pd.to_numeric(ddf["birads_score"], errors="coerce"))
                birads_row = {
                    "scope": scope_key,
                    "scope_name": scope_name,
                    "mode": mode,
                    "doctor_id": doctor_id,
                    "task": "birads",
                    **birads_metrics,
                    "auc": birads_auc,
                }
                doctor_rows.append(birads_row)
                task_doctor_rows["birads"].append(birads_row)

            pooled_truth_diag = diagnosis_to_binary(mode_df["truth_diagnosis"])
            pooled_pred_diag = diagnosis_to_binary(mode_df["diagnosis_std"])
            pooled_diag_metrics = metrics_binary(pooled_truth_diag, pooled_pred_diag)
            _, _, pooled_diag_auc, _ = build_roc(pooled_truth_diag, pooled_pred_diag)
            summary_rows.append(
                {
                    "scope": scope_key,
                    "scope_name": scope_name,
                    "mode": mode,
                    "task": "diagnosis",
                    "summary_type": "pooled_cases",
                    **pooled_diag_metrics,
                    "auc": pooled_diag_auc,
                    "ci_low": np.nan,
                    "ci_high": np.nan,
                    "n_doctors": int(len(doctor_ids)),
                }
            )

            pooled_birads_metrics = metrics_birads(mode_df["truth_birads_std"], mode_df["birads_std"])
            _, _, pooled_birads_auc, _ = build_roc(pooled_truth_diag, pd.to_numeric(mode_df["birads_score"], errors="coerce"))
            summary_rows.append(
                {
                    "scope": scope_key,
                    "scope_name": scope_name,
                    "mode": mode,
                    "task": "birads",
                    "summary_type": "pooled_cases",
                    **pooled_birads_metrics,
                    "auc": pooled_birads_auc,
                    "ci_low": np.nan,
                    "ci_high": np.nan,
                    "n_doctors": int(len(doctor_ids)),
                }
            )

            for task in ["diagnosis", "birads"]:
                rows = task_doctor_rows[task]
                if not rows:
                    continue
                summary_base = {
                    "scope": scope_key,
                    "scope_name": scope_name,
                    "mode": mode,
                    "task": task,
                    "summary_type": "doctor_mean_with_bootstrap_ci",
                    "n_doctors": int(len(rows)),
                }
                for metric in metric_keys:
                    values = [float(r.get(metric, np.nan)) for r in rows]
                    mean_val, ci_low, ci_high = bootstrap_mean_ci(values, n_bootstrap=n_bootstrap, seed=seed)
                    summary_rows.append(
                        {
                            **summary_base,
                            "metric": metric,
                            "value": mean_val,
                            "ci_low": ci_low,
                            "ci_high": ci_high,
                        }
                    )

    return pd.DataFrame(doctor_rows), pd.DataFrame(summary_rows)


def compute_consistency_vs_sub1(
    df: pd.DataFrame,
    n_bootstrap: int,
    n_permute: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    sig_rows = []
    doctor_order = get_consistency_focus_doctors()
    for doctor_id in doctor_order:
        doctor_group_df = df[df["doctor_id"] == doctor_id]
        if doctor_group_df.empty:
            continue
        group_key = str(doctor_group_df["group"].dropna().iloc[0])
        for mode in MODES:
            sub1 = df[(df["doctor_id"] == "sub_1") & (df["mode"] == mode)][["id", "diagnosis_std", "birads_std"]].copy()
            other = df[(df["doctor_id"] == doctor_id) & (df["mode"] == mode)][["id", "diagnosis_std", "birads_std"]].copy()
            pair = sub1.merge(other, on="id", how="inner", suffixes=("_sub1", "_other"))
            if pair.empty:
                continue
            pair = pair.rename(
                columns={
                    "diagnosis_std_sub1": "sub1_diagnosis_std",
                    "diagnosis_std_other": "other_diagnosis_std",
                    "birads_std_sub1": "sub1_birads_std",
                    "birads_std_other": "other_birads_std",
                }
            )
            for task in ["diagnosis", "birads"]:
                if task == "diagnosis":
                    sub1_vals = diagnosis_to_binary(pair["sub1_diagnosis_std"])
                    other_vals = diagnosis_to_binary(pair["other_diagnosis_std"])
                else:
                    valid = pair[["sub1_birads_std", "other_birads_std"]].copy()
                    valid = valid[
                        valid["sub1_birads_std"].isin(BIRADS_LABELS)
                        & valid["other_birads_std"].isin(BIRADS_LABELS)
                    ]
                    sub1_vals = valid["sub1_birads_std"]
                    other_vals = valid["other_birads_std"]
                metrics = _calc_consistency_metrics(sub1_vals, other_vals)
                ci = _bootstrap_consistency_ci(sub1_vals, other_vals, n_bootstrap=n_bootstrap, seed=seed)
                rows.append(
                    {
                        "doctor_id": doctor_id,
                        "group": group_key,
                        "group_name": GROUP_NAME_EN.get(group_key, group_key),
                        "mode": mode,
                        "task": task,
                        **metrics,
                        **ci,
                    }
                )

        sub1_ind = df[(df["doctor_id"] == "sub_1") & (df["mode"] == "independent")][["id", "diagnosis_std", "birads_std"]].copy()
        sub1_ast = df[(df["doctor_id"] == "sub_1") & (df["mode"] == "assisted")][["id", "diagnosis_std", "birads_std"]].copy()
        doc_ind = df[(df["doctor_id"] == doctor_id) & (df["mode"] == "independent")][["id", "diagnosis_std", "birads_std"]].copy()
        doc_ast = df[(df["doctor_id"] == doctor_id) & (df["mode"] == "assisted")][["id", "diagnosis_std", "birads_std"]].copy()
        pair_ind = sub1_ind.merge(doc_ind, on="id", how="inner", suffixes=("_sub1", "_other")).rename(
            columns={
                "diagnosis_std_sub1": "sub1_diagnosis_std",
                "diagnosis_std_other": "other_diagnosis_std",
                "birads_std_sub1": "sub1_birads_std",
                "birads_std_other": "other_birads_std",
            }
        )
        pair_ast = sub1_ast.merge(doc_ast, on="id", how="inner", suffixes=("_sub1", "_other")).rename(
            columns={
                "diagnosis_std_sub1": "sub1_diagnosis_std",
                "diagnosis_std_other": "other_diagnosis_std",
                "birads_std_sub1": "sub1_birads_std",
                "birads_std_other": "other_birads_std",
            }
        )
        for task in ["diagnosis", "birads"]:
            for metric in ["agreement", "kappa", "weighted_kappa"]:
                diff, p_value, n_used = _paired_perm_metric_p(
                    pair_ind,
                    pair_ast,
                    task=task,
                    metric=metric,
                    n_permute=n_permute,
                    seed=seed,
                )
                sig_rows.append(
                    {
                        "doctor_id": doctor_id,
                        "group": group_key,
                        "group_name": GROUP_NAME_EN.get(group_key, group_key),
                        "task": task,
                        "metric": metric,
                        "test_level": "sample_level",
                        "test": "paired_permutation_consistency_metric",
                        "diff_assisted_minus_independent": diff,
                        "p_value": p_value,
                        "n_paired": n_used,
                    }
                )
    return pd.DataFrame(rows), pd.DataFrame(sig_rows)


def plot_consistency_single_figures(
    consistency_df: pd.DataFrame,
    significance_df: pd.DataFrame,
    out_dir: Path,
) -> None:
    if consistency_df.empty:
        return
    metric_cfg = [
        ("agreement", "agreement_ci_low", "agreement_ci_high", "Agreement"),
        ("kappa", "kappa_ci_low", "kappa_ci_high", "Kappa"),
        ("weighted_kappa", "weighted_kappa_ci_low", "weighted_kappa_ci_high", "Weighted Kappa"),
    ]
    doctor_order = get_consistency_focus_doctors()
    doctor_labels = [CONSISTENCY_LABEL_MAP.get(doc, doc) for doc in doctor_order]
    boundary_positions = []
    running = 0
    for doctors in [GROUP_DOCTORS["low"], GROUP_DOCTORS["primary"]]:
        filtered = [doc for doc in doctors if doc in doctor_order]
        if not filtered:
            continue
        running += len(filtered)
        boundary_positions.append(running - 0.5)

    for task in ["diagnosis", "birads"]:
        task_df = consistency_df[consistency_df["task"] == task].copy()
        if task_df.empty:
            continue
        for metric_key, low_key, high_key, metric_title in metric_cfg:
            fig, ax = plt.subplots(figsize=(5.4, max(4.2, len(doctor_order) * 0.45)))
            right_edge = 1.0
            for mode, color, y_shift in [
                ("independent", DISPLAY_MODE_COLORS["independent"], -0.14),
                ("assisted", DISPLAY_MODE_COLORS["assisted"], 0.14),
            ]:
                mode_df = task_df[task_df["mode"] == mode].copy()
                y_map = {doc: idx for idx, doc in enumerate(doctor_order)}
                for _, row in mode_df.iterrows():
                    if row["doctor_id"] not in y_map or pd.isna(row[metric_key]):
                        continue
                    y = y_map[row["doctor_id"]] + y_shift
                    x = float(row[metric_key])
                    ax.scatter(x, y, color=color, edgecolor="none", s=30, zorder=3)
                    lo = row[low_key]
                    hi = row[high_key]
                    if pd.notna(lo) and pd.notna(hi):
                        ax.plot([lo, hi], [y, y], color="black", lw=0.9, zorder=2)
                        right_edge = max(right_edge, float(hi))
                    else:
                        right_edge = max(right_edge, x)

            sig_task_df = significance_df[
                (significance_df["task"] == task) & (significance_df["metric"] == metric_key)
            ].copy()
            p_lookup = {row["doctor_id"]: row["p_value"] for _, row in sig_task_df.iterrows()}
            x_text = right_edge + 0.04
            for idx, doctor_id in enumerate(doctor_order):
                ax.text(
                    x_text,
                    idx,
                    significance_stars(p_lookup.get(doctor_id, np.nan)),
                    va="center",
                    ha="left",
                    fontsize=8,
                )

            for boundary in boundary_positions[:-1]:
                ax.axhline(boundary, color="#bbbbbb", lw=0.8, linestyle="--", alpha=0.8)

            ax.set_yticks(range(len(doctor_order)))
            ax.set_yticklabels(doctor_labels)
            ax.set_xlabel(metric_title)
            ax.set_ylabel("Reader")
            ax.set_title(f"{task.capitalize()} {metric_title} vs sub_1")
            ax.set_xlim(-0.25, x_text + 0.18)
            style_axis(ax)
            handles = [
                plt.Line2D([0], [0], marker="o", linestyle="", markerfacecolor=DISPLAY_MODE_COLORS["independent"], markeredgecolor="none", label="Independent"),
                plt.Line2D([0], [0], marker="o", linestyle="", markerfacecolor=DISPLAY_MODE_COLORS["assisted"], markeredgecolor="none", label="Assisted"),
            ]
            ax.legend(handles=handles, loc="lower left", frameon=False, fontsize=6)
            fig.tight_layout()
            save_figure(fig, out_dir / f"{task}_{metric_key}_vs_sub1")


def build_4a4b_tables(
    df: pd.DataFrame,
    n_bootstrap: int,
    n_permute: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    per_doctor_rows = []
    summary_rows = []
    for group_key, doctors in GROUP_DOCTORS.items():
        for doctor_id in doctors:
            ddf = df[df["doctor_id"] == doctor_id].copy()
            if ddf.empty:
                continue
            for mode in MODES:
                mdf = ddf[ddf["mode"] == mode].copy()
                per_doctor_rows.append(
                    {
                        "group": group_key,
                        "group_zh": GROUP_NAME_ZH[group_key],
                        "group_en": GROUP_NAME_EN[group_key],
                        "doctor_id": doctor_id,
                        "mode": mode,
                        "count_4A": int((mdf["birads_std"] == "4A").sum()),
                        "count_4B": int((mdf["birads_std"] == "4B").sum()),
                    }
                )
    per_doctor_df = pd.DataFrame(per_doctor_rows)
    if per_doctor_df.empty:
        return per_doctor_df, pd.DataFrame()
    per_doctor_df["count_4A_4B"] = per_doctor_df["count_4A"] + per_doctor_df["count_4B"]

    for group_key in GROUP_DOCTORS:
        gdf = per_doctor_df[per_doctor_df["group"] == group_key].copy()
        for label, column in [("4A", "count_4A"), ("4B", "count_4B"), ("4A+4B", "count_4A_4B")]:
            for mode in MODES:
                values = gdf[gdf["mode"] == mode][column].astype(float).tolist()
                mean_val, ci_low, ci_high = bootstrap_mean_ci(values, n_bootstrap=n_bootstrap, seed=seed)
                summary_rows.append(
                    {
                        "group": group_key,
                        "group_zh": GROUP_NAME_ZH[group_key],
                        "group_en": GROUP_NAME_EN[group_key],
                        "label": label,
                        "mode": mode,
                        "summary_type": "mode_mean",
                        "mean_count_per_doctor": mean_val,
                        "ci_low": ci_low,
                        "ci_high": ci_high,
                        "n_doctors": len(values),
                        "p_value": np.nan,
                    }
                )
            pivot = gdf.pivot_table(index="doctor_id", columns="mode", values=column, aggfunc="first").reset_index()
            ind = pd.to_numeric(pivot.get("independent", pd.Series(dtype=float)), errors="coerce").to_numpy(dtype=float)
            ast = pd.to_numeric(pivot.get("assisted", pd.Series(dtype=float)), errors="coerce").to_numpy(dtype=float)
            diff, p_value, n_doctors = permutation_paired_diff(ind, ast, n_permute=n_permute, seed=seed)
            summary_rows.append(
                {
                    "group": group_key,
                    "group_zh": GROUP_NAME_ZH[group_key],
                    "group_en": GROUP_NAME_EN[group_key],
                    "label": label,
                    "mode": "paired",
                    "summary_type": "assisted_minus_independent",
                    "mean_count_per_doctor": diff,
                    "ci_low": np.nan,
                    "ci_high": np.nan,
                    "n_doctors": n_doctors,
                    "p_value": p_value,
                }
            )
    return per_doctor_df, pd.DataFrame(summary_rows)


def plot_4a4b_single_figure(
    summary_df: pd.DataFrame,
    label: str,
    output_base: Path,
) -> None:
    plot_df = summary_df[(summary_df["label"] == label) & (summary_df["summary_type"] == "mode_mean")].copy()
    if plot_df.empty:
        return
    ordered_groups = [get_summary_scope_name("high"), get_summary_scope_name("low"), get_summary_scope_name("primary")]
    plot_df["group_en"] = plot_df["group"].map(get_summary_scope_name)
    plot_df["group_en"] = pd.Categorical(plot_df["group_en"], categories=ordered_groups, ordered=True)
    plot_df = plot_df.sort_values(["group_en", "mode"])

    fig, ax = plt.subplots(figsize=(4.8, 3.8))
    x = np.arange(len(ordered_groups))
    width = 0.34
    mode_offsets = {"independent": -width / 2, "assisted": width / 2}
    mode_colors = DISPLAY_MODE_COLORS.copy()

    max_y = 0.0
    for mode in MODES:
        sdf = plot_df[plot_df["mode"] == mode].copy()
        heights = []
        ci_lows = []
        ci_highs = []
        for group_name in ordered_groups:
            row = sdf[sdf["group_en"] == group_name]
            if row.empty:
                heights.append(np.nan)
                ci_lows.append(np.nan)
                ci_highs.append(np.nan)
            else:
                heights.append(float(row["mean_count_per_doctor"].iloc[0]))
                ci_lows.append(float(row["ci_low"].iloc[0]) if pd.notna(row["ci_low"].iloc[0]) else np.nan)
                ci_highs.append(float(row["ci_high"].iloc[0]) if pd.notna(row["ci_high"].iloc[0]) else np.nan)
        positions = x + mode_offsets[mode]
        bars = ax.bar(positions, heights, width=width, color=mode_colors[mode], edgecolor="none", linewidth=0.0, label=mode.capitalize())
        for pos, height, low, high in zip(positions, heights, ci_lows, ci_highs):
            if pd.notna(height) and pd.notna(low) and pd.notna(high):
                err_low = max(0.0, height - low)
                err_high = max(0.0, high - height)
                if pd.notna(err_low) and pd.notna(err_high):
                    ax.errorbar(
                        pos,
                        height,
                        yerr=np.array([[err_low], [err_high]]),
                        fmt="none",
                        ecolor="#555555",
                        elinewidth=0.8,
                        capsize=3,
                        capthick=0.8,
                        zorder=4,
                    )
        for bar, height in zip(bars, heights):
            if pd.notna(height):
                bar_center = bar.get_x() + bar.get_width() / 2
                top_y = height
                idx = list(bars).index(bar)
                if idx < len(ci_highs) and pd.notna(ci_highs[idx]):
                    top_y = float(ci_highs[idx])
                ax.text(
                    bar_center,
                    top_y + max(0.03, max_y * 0.015 if max_y > 0 else 0.03),
                    f"{height:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                )
                max_y = max(max_y, height)
        max_y = max(max_y, np.nanmax([v for v in ci_highs if pd.notna(v)] or [0.0]))

    ax.set_xticks(x)
    ax.set_xticklabels(ordered_groups, rotation=20, ha="right")
    ax.set_ylabel("Mean cases per reader")
    ax.set_title(f"{label} Count per Reader")
    ax.legend(loc="upper right", bbox_to_anchor=(0.95, 1.00), frameon=False)
    if label == "4A":
        ax.set_ylim(0, 155)
    else:
        ax.set_ylim(0, max(1.0, max_y * 1.24))
    style_axis(ax)
    fig.tight_layout()
    save_figure(fig, output_base)


def main() -> None:
    args = parse_args()
    setup_nature_style()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = args.output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    analysis_df = load_analysis_table(args.subs_dir, args.questionnaire)
    analysis_df.to_csv(args.output_dir / "analysis_long_table.csv", index=False, encoding="utf-8-sig")

    truth_df = build_truth_table(args.questionnaire)
    model_csv_path = resolve_model_csv(args.model_birads_csv)
    model_df = load_model_predictions(model_csv_path, truth_df)
    model_df.to_csv(args.output_dir / "model_predictions_long_table.csv", index=False, encoding="utf-8-sig")

    mode_model_summary_df, mode_model_sig_df, mode_model_points_df = export_mode_vs_model_figures(
        analysis_df,
        model_df,
        out_dir=figures_dir,
        n_bootstrap=args.bootstrap_n,
        n_permute=args.permute_n,
        seed=args.seed,
    )
    mode_model_summary_df.to_csv(args.output_dir / "birads_roc_mode_vs_model_summary.csv", index=False, encoding="utf-8-sig")
    mode_model_sig_df.to_csv(args.output_dir / "birads_roc_mode_vs_model_significance.csv", index=False, encoding="utf-8-sig")
    mode_model_points_df.to_csv(args.output_dir / "birads_roc_mode_vs_model_curve_points.csv", index=False, encoding="utf-8-sig")

    mode_compare_summary_df, mode_compare_sig_df, mode_compare_points_df = export_independent_vs_assisted_figures(
        analysis_df,
        out_dir=figures_dir,
        n_bootstrap=args.bootstrap_n,
        n_permute=args.permute_n,
        seed=args.seed,
    )
    mode_compare_summary_df.to_csv(args.output_dir / "birads_roc_independent_vs_assisted_summary.csv", index=False, encoding="utf-8-sig")
    mode_compare_sig_df.to_csv(args.output_dir / "birads_roc_independent_vs_assisted_significance.csv", index=False, encoding="utf-8-sig")
    mode_compare_points_df.to_csv(args.output_dir / "birads_roc_independent_vs_assisted_curve_points.csv", index=False, encoding="utf-8-sig")

    doctor_metric_df, metric_summary_df = compute_performance_metrics(
        analysis_df,
        n_bootstrap=args.bootstrap_n,
        seed=args.seed,
    )
    doctor_metric_df.to_csv(args.output_dir / "diagnosis_performance_doctor_level.csv", index=False, encoding="utf-8-sig")
    metric_summary_df.to_csv(args.output_dir / "diagnosis_performance_summary.csv", index=False, encoding="utf-8-sig")

    group_time_df, group_time_test_df = analyze_time_by_group(analysis_df, out_dir=args.output_dir)
    plot_time_summary_figures(
        group_time_df,
        group_time_test_df,
        output_dir=figures_dir / "time_subjective",
    )

    subjective_long_df, subjective_wide_df = analyze_subjective_scores_by_group(analysis_df, out_dir=args.output_dir)
    subjective_long_df.to_csv(args.output_dir / "group_subjective_score_distribution_long.csv", index=False, encoding="utf-8-sig")
    subjective_wide_df.to_csv(args.output_dir / "group_subjective_score_distribution_wide.csv", index=False, encoding="utf-8-sig")
    plot_subjective_score_summary_figures(
        subjective_long_df,
        output_dir=figures_dir / "time_subjective",
    )

    four_ab_doctor_df, four_ab_summary_df = build_4a4b_tables(
        analysis_df,
        n_bootstrap=args.bootstrap_n,
        n_permute=args.permute_n,
        seed=args.seed,
    )
    four_ab_doctor_df.to_csv(args.output_dir / "group_4A_4B_per_doctor.csv", index=False, encoding="utf-8-sig")
    four_ab_summary_df.to_csv(args.output_dir / "group_4A_4B_summary.csv", index=False, encoding="utf-8-sig")
    for label, suffix in [("4A", "4A"), ("4B", "4B"), ("4A+4B", "4A_4B_combined")]:
        plot_4a4b_single_figure(
            four_ab_summary_df,
            label=label,
            output_base=figures_dir / "counts_4a_4b" / f"group_{suffix}_count_bar",
        )

    consistency_df, consistency_sig_df = compute_consistency_vs_sub1(
        analysis_df,
        n_bootstrap=args.bootstrap_n,
        n_permute=args.permute_n,
        seed=args.seed,
    )
    consistency_df.to_csv(args.output_dir / "consistency_vs_sub1_per_doctor.csv", index=False, encoding="utf-8-sig")
    consistency_sig_df.to_csv(args.output_dir / "consistency_vs_sub1_significance.csv", index=False, encoding="utf-8-sig")
    plot_consistency_single_figures(
        consistency_df,
        consistency_sig_df,
        out_dir=figures_dir / "consistency_vs_sub1",
    )

    print(f"输出目录: {args.output_dir.resolve()}")
    print(f"分析长表: {(args.output_dir / 'analysis_long_table.csv').resolve()}")
    print(f"模式vs模型 ROC 汇总: {(args.output_dir / 'birads_roc_mode_vs_model_summary.csv').resolve()}")
    print(f"模式vs模型 显著性: {(args.output_dir / 'birads_roc_mode_vs_model_significance.csv').resolve()}")
    print(f"前后模式 ROC 汇总: {(args.output_dir / 'birads_roc_independent_vs_assisted_summary.csv').resolve()}")
    print(f"前后模式 显著性: {(args.output_dir / 'birads_roc_independent_vs_assisted_significance.csv').resolve()}")
    print(f"诊断性能医生级: {(args.output_dir / 'diagnosis_performance_doctor_level.csv').resolve()}")
    print(f"诊断性能汇总: {(args.output_dir / 'diagnosis_performance_summary.csv').resolve()}")
    print(f"一致性医生级: {(args.output_dir / 'consistency_vs_sub1_per_doctor.csv').resolve()}")
    print(f"一致性显著性: {(args.output_dir / 'consistency_vs_sub1_significance.csv').resolve()}")
    print(f"4A/4B 医生级统计: {(args.output_dir / 'group_4A_4B_per_doctor.csv').resolve()}")
    print(f"4A/4B 汇总统计: {(args.output_dir / 'group_4A_4B_summary.csv').resolve()}")


if __name__ == "__main__":
    main()
