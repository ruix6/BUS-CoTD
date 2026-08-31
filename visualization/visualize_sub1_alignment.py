import argparse
import re
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    auc,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_score,
    roc_curve,
)

from visualize_grouped_subs_analysis import get_reader_display_name

ROC_LEGEND_FONTSIZE = 18


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze alignment against sub_1 independent diagnosis.")
    parser.add_argument("--subs-dir", type=Path, default=Path("subs"))
    parser.add_argument("--baseline-id", type=str, default="sub_1")
    parser.add_argument("--output-dir", type=Path, default=Path("analysis_sub1_alignment"))
    return parser.parse_args()


def setup_plot_style() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    sns.set_theme(style="white")


def style_axis(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1.6)
    ax.spines["bottom"].set_linewidth(1.6)
    ax.tick_params(axis="both", which="major", direction="out", width=1.5, length=6)


def read_csv_fallback(path: Path) -> pd.DataFrame:
    for encoding in ("utf-8-sig", "utf-8", "gbk"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except Exception:
            continue
    return pd.read_csv(path)


def normalize_diagnosis(value: object) -> Optional[str]:
    if pd.isna(value):
        return pd.NA
    text = str(value).strip().lower()
    mapping = {
        "benign": "benign",
        "良性": "benign",
        "malignant": "malignant",
        "恶性": "malignant",
    }
    return mapping.get(text, pd.NA)


def normalize_birads(value: object) -> Optional[str]:
    if pd.isna(value):
        return pd.NA
    text = str(value).strip().upper()
    text = text.replace("Ｂ", "B").replace("Ａ", "A").replace("Ｃ", "C")
    text = text.replace("BI-RADS", "").replace("BIRADS", "")
    text = text.replace("分级", "").replace("评级", "").replace("类", "").replace("级", "")
    text = text.replace("：", "").replace(":", "")
    text = text.replace(" ", "")
    text = text.replace("+", "")
    text = text.replace("Ⅱ", "2").replace("Ⅲ", "3").replace("Ⅳ", "4").replace("Ⅴ", "5").replace("Ⅵ", "6")
    if text in {"2或3", "2/3", "2-3", "2~3"}:
        return "3"
    if text in {"3", "4A", "4B", "4C", "5", "6"}:
        return text
    if re.fullmatch(r"[0-9]+", text):
        if text == "2":
            return "3"
        if text in {"3", "5", "6"}:
            return text
        if text == "4":
            return "4A"
    match = re.search(r"4[ABC]", text)
    if match:
        return match.group(0)
    digit_match = re.search(r"[356]", text)
    if digit_match:
        return digit_match.group(0)
    return pd.NA


def birads_score(value: object) -> Optional[float]:
    mapping = {"3": 1.0, "4A": 2.0, "4B": 3.0, "4C": 4.0, "5": 5.0}
    return mapping.get(value, pd.NA)


def diagnosis_to_binary(series: pd.Series) -> pd.Series:
    mapped = series.map({"benign": 0, "malignant": 1})
    return pd.to_numeric(mapped, errors="coerce")


def discover_latest_csv(doctor_dir: Path, mode: str) -> Optional[Path]:
    files = sorted(
        [p for p in doctor_dir.glob(f"survey_results_{mode}_*.csv") if p.is_file()],
        key=lambda x: x.stat().st_mtime,
        reverse=True,
    )
    return files[0] if files else None


def load_mode_data(file_path: Path, doctor_id: str, mode: str) -> pd.DataFrame:
    df = read_csv_fallback(file_path)
    if "id" not in df.columns:
        raise ValueError(f"{file_path} 缺少 id 列。")
    if "diagnosis" not in df.columns:
        df["diagnosis"] = pd.NA
    if "birads" not in df.columns:
        df["birads"] = pd.NA
    out = pd.DataFrame()
    out["doctor_id"] = doctor_id
    out["mode"] = mode
    out["id"] = pd.to_numeric(df["id"], errors="coerce").astype("Int64")
    out["diagnosis_std"] = df["diagnosis"].apply(normalize_diagnosis)
    out["diagnosis_bin"] = diagnosis_to_binary(out["diagnosis_std"])
    out["birads_std"] = df["birads"].apply(normalize_birads)
    out["birads_score"] = out["birads_std"].apply(birads_score)
    return out.dropna(subset=["id"]).copy()


def plot_confusion_binary(y_true: pd.Series, y_pred: pd.Series, title: str, save_path: Path) -> None:
    valid = pd.DataFrame({"y_true": y_true, "y_pred": y_pred}).dropna()
    if valid.empty:
        return
    cm = confusion_matrix(valid["y_true"], valid["y_pred"], labels=[0, 1], normalize="true")
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    sns.heatmap(
        cm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        cbar=False,
        vmin=0.0,
        vmax=1.0,
        xticklabels=["Benign", "Malignant"],
        yticklabels=["Benign", "Malignant"],
        ax=ax,
    )
    ax.set_xlabel("Other Doctor")
    ax.set_ylabel("sub_1")
    ax.set_title(title)
    style_axis(ax)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_multiclass(y_true: pd.Series, y_pred: pd.Series, title: str, save_path: Path) -> None:
    labels = ["3", "4A", "4B", "4C", "5"]
    valid = pd.DataFrame({"y_true": y_true, "y_pred": y_pred}).dropna()
    valid = valid[valid["y_true"].isin(labels) & valid["y_pred"].isin(labels)]
    if valid.empty:
        return
    cm = confusion_matrix(valid["y_true"], valid["y_pred"], labels=labels, normalize="true")
    fig, ax = plt.subplots(figsize=(6.0, 5.0))
    sns.heatmap(
        cm,
        annot=True,
        fmt=".2f",
        cmap="GnBu",
        cbar=False,
        vmin=0.0,
        vmax=1.0,
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
    )
    ax.set_xlabel("Other Doctor BI-RADS")
    ax.set_ylabel("sub_1 BI-RADS")
    ax.set_title(title)
    style_axis(ax)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def build_roc(y_true: pd.Series, y_score: pd.Series) -> tuple[np.ndarray, np.ndarray, float, int]:
    valid = pd.DataFrame({"y_true": y_true, "y_score": y_score}).dropna()
    n_used = int(len(valid))
    if n_used == 0 or valid["y_true"].nunique() < 2:
        return np.array([0.0, 1.0]), np.array([0.0, 1.0]), np.nan, n_used
    fpr, tpr, _ = roc_curve(valid["y_true"], valid["y_score"])
    return fpr, tpr, float(auc(fpr, tpr)), n_used


def build_roc_cutoff_table(y_true: pd.Series, y_score: pd.Series) -> tuple[pd.DataFrame, dict]:
    valid = pd.DataFrame({"y_true": y_true, "y_score": y_score}).dropna()
    if valid.empty or valid["y_true"].nunique() < 2:
        empty_df = pd.DataFrame(
            columns=["threshold", "sensitivity", "specificity", "fpr", "tpr", "youden_index"]
        )
        best = {"cutoff_best_youden": np.nan, "sensitivity_at_best": np.nan, "specificity_at_best": np.nan, "youden_index_best": np.nan}
        return empty_df, best
    fpr, tpr, thresholds = roc_curve(valid["y_true"], valid["y_score"])
    specificity = 1.0 - fpr
    youden = tpr - fpr
    cutoff_df = pd.DataFrame(
        {
            "threshold": thresholds,
            "sensitivity": tpr,
            "specificity": specificity,
            "fpr": fpr,
            "tpr": tpr,
            "youden_index": youden,
        }
    )
    best_idx = int(np.nanargmax(youden))
    best = {
        "cutoff_best_youden": float(thresholds[best_idx]),
        "sensitivity_at_best": float(tpr[best_idx]),
        "specificity_at_best": float(specificity[best_idx]),
        "youden_index_best": float(youden[best_idx]),
    }
    return cutoff_df, best


def confusion_metrics_binary(y_true: pd.Series, y_pred: pd.Series) -> dict:
    valid = pd.DataFrame({"y_true": y_true, "y_pred": y_pred}).dropna()
    if valid.empty:
        return {
            "n_used": 0,
            "accuracy": np.nan,
            "balanced_accuracy": np.nan,
            "kappa": np.nan,
            "weighted_kappa": np.nan,
            "precision": np.nan,
            "f1_score": np.nan,
        }
    n_used = int(len(valid))
    accuracy = float((valid["y_true"] == valid["y_pred"]).mean())
    balanced_accuracy = float(balanced_accuracy_score(valid["y_true"], valid["y_pred"]))
    kappa = float(cohen_kappa_score(valid["y_true"], valid["y_pred"]))
    weighted_kappa = float(cohen_kappa_score(valid["y_true"], valid["y_pred"], weights="quadratic"))
    precision = float(precision_score(valid["y_true"], valid["y_pred"], average='weighted', zero_division=0))
    f1 = float(f1_score(valid["y_true"], valid["y_pred"], average='weighted', zero_division=0))
    return {
        "n_used": n_used,
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "kappa": kappa,
        "weighted_kappa": weighted_kappa,
        "precision": precision,
        "f1_score": f1,
    }


def confusion_metrics_birads(y_true: pd.Series, y_pred: pd.Series) -> dict:
    labels = ["3", "4A", "4B", "4C", "5"]
    valid = pd.DataFrame({"y_true": y_true, "y_pred": y_pred}).dropna()
    valid = valid[valid["y_true"].isin(labels) & valid["y_pred"].isin(labels)]
    if valid.empty:
        return {
            "n_used": 0,
            "accuracy": np.nan,
            "balanced_accuracy": np.nan,
            "kappa": np.nan,
            "weighted_kappa": np.nan,
            "precision": np.nan,
            "f1_score": np.nan,
        }
    n_used = int(len(valid))
    accuracy = float((valid["y_true"] == valid["y_pred"]).mean())
    balanced_accuracy = float(balanced_accuracy_score(valid["y_true"], valid["y_pred"]))
    kappa = float(cohen_kappa_score(valid["y_true"], valid["y_pred"]))
    weighted_kappa = float(cohen_kappa_score(valid["y_true"], valid["y_pred"], weights="quadratic"))
    precision = float(precision_score(valid["y_true"], valid["y_pred"], average="weighted", zero_division=0))
    f1 = float(f1_score(valid["y_true"], valid["y_pred"], average="weighted", zero_division=0))
    return {
        "n_used": n_used,
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "kappa": kappa,
        "weighted_kappa": weighted_kappa,
        "precision": precision,
        "f1_score": f1,
    }


def plot_roc_curves(curves: list[dict], title: str, save_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 6))
    has_curve = False
    for item in curves:
        if item["fpr"] is None or item["tpr"] is None:
            continue
        label = item["label"]
        if pd.notna(item["auc"]):
            label = f"{label} (AUC={item['auc']:.3f}, n={item['n_used']})"
        ax.plot(item["fpr"], item["tpr"], lw=2.2, label=label)
        has_curve = True
    ax.plot([0, 1], [0, 1], linestyle="--", color="black", lw=1.6, label="Reference")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title(title)
    style_axis(ax)
    if has_curve:
        ax.legend(
            loc="lower right",
            frameon=False,
            fontsize=ROC_LEGEND_FONTSIZE,
            handlelength=2.4,
            labelspacing=0.55,
        )
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def analyze_pair(df_pair: pd.DataFrame, doctor_id: str, mode: str, out_dir: Path) -> tuple[list[dict], list[dict]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    roc_rows: list[dict] = []
    cutoff_rows: list[dict] = []
    confusion_rows: list[dict] = []
    display_name = get_reader_display_name(doctor_id)

    plot_confusion_binary(
        df_pair["sub1_diagnosis_bin"],
        df_pair["other_diagnosis_bin"],
        title=f"{display_name} ({mode}) Diagnosis Alignment",
        save_path=out_dir / f"diagnosis_confusion_{mode}.png",
    )
    plot_confusion_multiclass(
        df_pair["sub1_birads_std"],
        df_pair["other_birads_std"],
        title=f"{display_name} ({mode}) BI-RADS Alignment",
        save_path=out_dir / f"birads_confusion_{mode}.png",
    )
    diag_cm = confusion_metrics_binary(df_pair["sub1_diagnosis_bin"], df_pair["other_diagnosis_bin"])
    birads_cm = confusion_metrics_birads(df_pair["sub1_birads_std"], df_pair["other_birads_std"])
    confusion_rows.append(
        {
            "doctor_id": doctor_id,
            "mode": mode,
            "task": "diagnosis",
            "n_used": diag_cm["n_used"],
            "accuracy": diag_cm["accuracy"],
            "balanced_accuracy": diag_cm["balanced_accuracy"],
            "kappa": diag_cm["kappa"],
            "weighted_kappa": diag_cm["weighted_kappa"],
            "precision": diag_cm["precision"],
            "f1_score": diag_cm["f1_score"],
        }
    )
    confusion_rows.append(
        {
            "doctor_id": doctor_id,
            "mode": mode,
            "task": "birads",
            "n_used": birads_cm["n_used"],
            "accuracy": birads_cm["accuracy"],
            "balanced_accuracy": birads_cm["balanced_accuracy"],
            "kappa": birads_cm["kappa"],
            "weighted_kappa": birads_cm["weighted_kappa"],
            "precision": birads_cm["precision"],
            "f1_score": birads_cm["f1_score"],
        }
    )

    fpr_d, tpr_d, auc_d, n_d = build_roc(df_pair["sub1_diagnosis_bin"], df_pair["other_diagnosis_bin"])
    plot_roc_curves(
        [{"label": f"{display_name}-{mode}", "fpr": fpr_d, "tpr": tpr_d, "auc": auc_d, "n_used": n_d}],
        title=f"{display_name} ({mode}) Diagnosis ROC (sub_1 as reference)",
        save_path=out_dir / f"diagnosis_roc_{mode}.png",
    )
    roc_rows.append(
        {"doctor_id": doctor_id, "mode": mode, "metric": "diagnosis", "auc": auc_d, "n_used": n_d}
    )
    diag_cutoff_df, diag_best = build_roc_cutoff_table(df_pair["sub1_diagnosis_bin"], df_pair["other_diagnosis_bin"])
    if not diag_cutoff_df.empty:
        diag_cutoff_df.insert(0, "doctor_id", doctor_id)
        diag_cutoff_df.insert(1, "mode", mode)
        diag_cutoff_df.insert(2, "metric", "diagnosis")
        cutoff_rows.extend(diag_cutoff_df.to_dict("records"))
    roc_rows.append(
        {"doctor_id": doctor_id, "mode": mode, "metric": "diagnosis_best_cutoff", **diag_best, "n_used": n_d}
    )

    fpr_b, tpr_b, auc_b, n_b = build_roc(df_pair["sub1_diagnosis_bin"], df_pair["other_birads_score"])
    plot_roc_curves(
        [{"label": f"{display_name}-{mode}", "fpr": fpr_b, "tpr": tpr_b, "auc": auc_b, "n_used": n_b}],
        title=f"{display_name} ({mode}) BI-RADS ROC (sub_1 diagnosis as reference)",
        save_path=out_dir / f"birads_roc_{mode}.png",
    )
    roc_rows.append(
        {"doctor_id": doctor_id, "mode": mode, "metric": "birads", "auc": auc_b, "n_used": n_b}
    )
    birads_cutoff_df, birads_best = build_roc_cutoff_table(df_pair["sub1_diagnosis_bin"], df_pair["other_birads_score"])
    if not birads_cutoff_df.empty:
        birads_cutoff_df.insert(0, "doctor_id", doctor_id)
        birads_cutoff_df.insert(1, "mode", mode)
        birads_cutoff_df.insert(2, "metric", "birads")
        cutoff_rows.extend(birads_cutoff_df.to_dict("records"))
    roc_rows.append(
        {"doctor_id": doctor_id, "mode": mode, "metric": "birads_best_cutoff", **birads_best, "n_used": n_b}
    )
    return roc_rows, confusion_rows, cutoff_rows


def main() -> None:
    args = parse_args()
    setup_plot_style()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    subs_dir = args.subs_dir
    baseline_dir = subs_dir / args.baseline_id
    if not baseline_dir.exists():
        raise RuntimeError(f"未找到基准医生目录: {baseline_dir}")

    baseline_file = discover_latest_csv(baseline_dir, mode="independent")
    if baseline_file is None:
        raise RuntimeError(f"{args.baseline_id} 缺少 independent 文件。")
    baseline_df = load_mode_data(baseline_file, doctor_id=args.baseline_id, mode="independent").rename(
        columns={
            "diagnosis_std": "sub1_diagnosis_std",
            "diagnosis_bin": "sub1_diagnosis_bin",
            "birads_std": "sub1_birads_std",
            "birads_score": "sub1_birads_score",
        }
    )

    compare_modes = ["independent", "assisted"]
    all_pairs: list[pd.DataFrame] = []
    roc_rows: list[dict] = []
    metric_rows: list[dict] = []
    confusion_rows: list[dict] = []
    cutoff_rows: list[dict] = []

    for doctor_dir in sorted([p for p in subs_dir.glob("sub_*") if p.is_dir()]):
        doctor_id = doctor_dir.name
        if doctor_id == args.baseline_id:
            continue
        doctor_out = args.output_dir / "per_doctor" / doctor_id
        doctor_out.mkdir(parents=True, exist_ok=True)

        for mode in compare_modes:
            file_path = discover_latest_csv(doctor_dir, mode=mode)
            if file_path is None:
                continue
            other_df = load_mode_data(file_path, doctor_id=doctor_id, mode=mode).rename(
                columns={
                    "diagnosis_std": "other_diagnosis_std",
                    "diagnosis_bin": "other_diagnosis_bin",
                    "birads_std": "other_birads_std",
                    "birads_score": "other_birads_score",
                }
            )
            pair_df = baseline_df.merge(other_df, on="id", how="inner")
            if pair_df.empty:
                continue
            pair_df["doctor_id"] = doctor_id
            pair_df["mode"] = mode
            all_pairs.append(pair_df.copy())

            doctor_roc_rows, doctor_confusion_rows, doctor_cutoff_rows = analyze_pair(
                pair_df, doctor_id=doctor_id, mode=mode, out_dir=doctor_out
            )
            roc_rows.extend(doctor_roc_rows)
            confusion_rows.extend(doctor_confusion_rows)
            cutoff_rows.extend(doctor_cutoff_rows)
            agree_diag = float((pair_df["sub1_diagnosis_std"] == pair_df["other_diagnosis_std"]).mean())
            valid_b = pair_df[["sub1_birads_std", "other_birads_std"]].dropna()
            agree_b = float((valid_b["sub1_birads_std"] == valid_b["other_birads_std"]).mean()) if not valid_b.empty else np.nan
            metric_rows.append(
                {
                    "doctor_id": doctor_id,
                    "mode": mode,
                    "n_matched_cases": int(len(pair_df)),
                    "diagnosis_agreement": agree_diag,
                    "birads_agreement": agree_b,
                }
            )

    if not all_pairs:
        raise RuntimeError("未找到可用于与 sub_1 对齐分析的数据。")

    all_df = pd.concat(all_pairs, ignore_index=True)
    all_df.to_csv(args.output_dir / "alignment_long_table.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(metric_rows).to_csv(args.output_dir / "alignment_metrics.csv", index=False, encoding="utf-8-sig")

    overall_dir = args.output_dir / "overall"
    overall_dir.mkdir(parents=True, exist_ok=True)
    overall_roc_rows = []

    for mode in compare_modes:
        mode_df = all_df[all_df["mode"] == mode].copy()
        if mode_df.empty:
            continue
        plot_confusion_binary(
            mode_df["sub1_diagnosis_bin"],
            mode_df["other_diagnosis_bin"],
            title=f"Overall ({mode}) Diagnosis Alignment",
            save_path=overall_dir / f"diagnosis_confusion_{mode}.png",
        )
        plot_confusion_multiclass(
            mode_df["sub1_birads_std"],
            mode_df["other_birads_std"],
            title=f"Overall ({mode}) BI-RADS Alignment",
            save_path=overall_dir / f"birads_confusion_{mode}.png",
        )
        fpr_d, tpr_d, auc_d, n_d = build_roc(mode_df["sub1_diagnosis_bin"], mode_df["other_diagnosis_bin"])
        fpr_b, tpr_b, auc_b, n_b = build_roc(mode_df["sub1_diagnosis_bin"], mode_df["other_birads_score"])
        overall_roc_rows.append({"doctor_id": "overall", "mode": mode, "metric": "diagnosis", "auc": auc_d, "n_used": n_d})
        overall_roc_rows.append({"doctor_id": "overall", "mode": mode, "metric": "birads", "auc": auc_b, "n_used": n_b})
        overall_diag_cm = confusion_metrics_binary(mode_df["sub1_diagnosis_bin"], mode_df["other_diagnosis_bin"])
        overall_birads_cm = confusion_metrics_birads(mode_df["sub1_birads_std"], mode_df["other_birads_std"])
        confusion_rows.append(
            {
                "doctor_id": "overall",
                "mode": mode,
                "task": "diagnosis",
                "n_used": overall_diag_cm["n_used"],
                "accuracy": overall_diag_cm["accuracy"],
                "balanced_accuracy": overall_diag_cm["balanced_accuracy"],
                "kappa": overall_diag_cm["kappa"],
                "weighted_kappa": overall_diag_cm["weighted_kappa"],
                "precision": overall_diag_cm["precision"],
                "f1_score": overall_diag_cm["f1_score"],
            }
        )
        confusion_rows.append(
            {
                "doctor_id": "overall",
                "mode": mode,
                "task": "birads",
                "n_used": overall_birads_cm["n_used"],
                "accuracy": overall_birads_cm["accuracy"],
                "balanced_accuracy": overall_birads_cm["balanced_accuracy"],
                "kappa": overall_birads_cm["kappa"],
                "weighted_kappa": overall_birads_cm["weighted_kappa"],
                "precision": overall_birads_cm["precision"],
                "f1_score": overall_birads_cm["f1_score"],
            }
        )
        diag_cutoff_df, diag_best = build_roc_cutoff_table(mode_df["sub1_diagnosis_bin"], mode_df["other_diagnosis_bin"])
        if not diag_cutoff_df.empty:
            diag_cutoff_df.insert(0, "doctor_id", "overall")
            diag_cutoff_df.insert(1, "mode", mode)
            diag_cutoff_df.insert(2, "metric", "diagnosis")
            cutoff_rows.extend(diag_cutoff_df.to_dict("records"))
        cutoff_rows.append({"doctor_id": "overall", "mode": mode, "metric": "diagnosis_best_cutoff", **diag_best})
        birads_cutoff_df, birads_best = build_roc_cutoff_table(mode_df["sub1_diagnosis_bin"], mode_df["other_birads_score"])
        if not birads_cutoff_df.empty:
            birads_cutoff_df.insert(0, "doctor_id", "overall")
            birads_cutoff_df.insert(1, "mode", mode)
            birads_cutoff_df.insert(2, "metric", "birads")
            cutoff_rows.extend(birads_cutoff_df.to_dict("records"))
        cutoff_rows.append({"doctor_id": "overall", "mode": mode, "metric": "birads_best_cutoff", **birads_best})

    roc_df = pd.DataFrame(roc_rows + overall_roc_rows)
    roc_df.to_csv(args.output_dir / "roc_stats.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(confusion_rows).to_csv(args.output_dir / "confusion_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(cutoff_rows).to_csv(args.output_dir / "roc_cutoffs.csv", index=False, encoding="utf-8-sig")
    best_cutoff_df = roc_df[roc_df["metric"].astype(str).str.contains("best_cutoff", na=False)].copy()
    best_cutoff_df.to_csv(args.output_dir / "roc_best_cutoffs.csv", index=False, encoding="utf-8-sig")

    for metric in ["diagnosis", "birads"]:
        mode_curves = []
        for mode in compare_modes:
            mode_df = all_df[all_df["mode"] == mode].copy()
            if mode_df.empty:
                continue
            if metric == "diagnosis":
                fpr, tpr, auc_val, n_used = build_roc(mode_df["sub1_diagnosis_bin"], mode_df["other_diagnosis_bin"])
            else:
                fpr, tpr, auc_val, n_used = build_roc(mode_df["sub1_diagnosis_bin"], mode_df["other_birads_score"])
            mode_curves.append({"label": mode.capitalize(), "fpr": fpr, "tpr": tpr, "auc": auc_val, "n_used": n_used})
        plot_roc_curves(
            mode_curves,
            title=f"Overall {metric.capitalize()} ROC (sub_1 as reference)",
            save_path=overall_dir / f"{metric}_roc_overall_compare_modes.png",
        )

    print(f"输出目录: {args.output_dir.resolve()}")
    print(f"对齐长表: {(args.output_dir / 'alignment_long_table.csv').resolve()}")
    print(f"指标汇总: {(args.output_dir / 'alignment_metrics.csv').resolve()}")
    print(f"ROC统计: {(args.output_dir / 'roc_stats.csv').resolve()}")
    print(f"混淆矩阵指标: {(args.output_dir / 'confusion_metrics.csv').resolve()}")
    print(f"ROC阈值: {(args.output_dir / 'roc_cutoffs.csv').resolve()}")
    print(f"ROC最佳阈值: {(args.output_dir / 'roc_best_cutoffs.csv').resolve()}")


if __name__ == "__main__":
    main()
