import argparse
import re
from itertools import combinations
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import binomtest, chi2, chi2_contingency, ttest_rel
from sklearn.metrics import (
    auc,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_score,
    roc_curve,
)


GROUP_DOCTORS = {
    "high": ["sub_1", "sub_2", "sub_5"],
    "low": ["sub_3", "sub_8", "sub_9"],
    "primary": ["sub_4", "sub_6", "sub_11"],
}
GROUP_NAME_ZH = {"high": "高年资组", "low": "低年资组", "primary": "基层医院组"}
GROUP_NAME_EN = {"high": "Senior Group", "low": "Junior Group", "primary": "Primary Group"}
CONSISTENCY_LABEL_MAP = {
    "sub_1": "senior_reader_1",
    "sub_2": "senior_reader_2",
    "sub_5": "senior_reader_3",
    "sub_3": "junior_reader_1",
    "sub_8": "junior_reader_2",
    "sub_9": "junior_reader_3",
    "sub_4": "primary_reader_1",
    "sub_6": "primary_reader_2",
    "sub_11": "primary_reader_3",
}
ALL_DOCTORS = sorted({d for doctors in GROUP_DOCTORS.values() for d in doctors})
MODES = ["independent", "assisted"]
BIRADS_LABELS = ["3", "4A", "4B", "4C", "5"]
DISPLAY_MODE_COLORS = {
    "independent": "#C9C6F3",
    "assisted": "#9BD4D0",
}
ROC_LEGEND_FONTSIZE = 18


def get_reader_display_name(doctor_id: str) -> str:
    return CONSISTENCY_LABEL_MAP.get(doctor_id, doctor_id)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Grouped doctor analysis with consistency against sub_1.")
    parser.add_argument("--subs-dir", type=Path, default=Path("subs"))
    parser.add_argument("--questionnaire", type=Path, default=Path("questionnaire.xlsx"))
    parser.add_argument("--output-dir", type=Path, default=Path("analysis_grouped_subs"))
    parser.add_argument("--model-birads-csv", type=Path, default=Path("InternVL3_BIRADS.csv"))
    parser.add_argument("--bootstrap-n", type=int, default=1000)
    parser.add_argument("--permute-n", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def setup_plot_style() -> None:
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman", "Times", "DejaVu Serif", "Microsoft YaHei"]
    plt.rcParams["font.sans-serif"] = ["Times New Roman", "Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    sns.set_theme(style="white")
    plt.rcParams["axes.labelsize"] = 14
    plt.rcParams["axes.titlesize"] = 15
    plt.rcParams["xtick.labelsize"] = 11
    plt.rcParams["ytick.labelsize"] = 11
    plt.rcParams["legend.fontsize"] = 10
    plt.rcParams["font.size"] = 12


def style_axis(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1.8)
    ax.spines["bottom"].set_linewidth(1.8)
    ax.xaxis.set_ticks_position("bottom")
    ax.yaxis.set_ticks_position("left")
    ax.tick_params(axis="both", which="major", direction="out", width=1.6, length=6, bottom=True, left=True, top=False, right=False)


def significance_stars(p_value: float) -> str:
    if pd.isna(p_value) or p_value > 0.05:
        return "n.s."
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    return "*"


def read_csv_fallback(path: Path) -> pd.DataFrame:
    for encoding in ("utf-8-sig", "utf-8", "gbk"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except Exception:
            continue
    return pd.read_csv(path)


def ensure_columns(df: pd.DataFrame, required: list[str]) -> pd.DataFrame:
    for col in required:
        if col not in df.columns:
            df[col] = pd.NA
    return df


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


def parse_truth_diagnosis(original_path: object) -> Optional[str]:
    if pd.isna(original_path):
        return pd.NA
    text = str(original_path).replace("\\", "/").lower()
    if "/benign/" in text:
        return "benign"
    if "/malignant/" in text:
        return "malignant"
    return pd.NA


def find_birads_column(df: pd.DataFrame) -> str:
    candidates = ["BI_RADS", "BI-RADS", "birads", "BIRADS", "BI RADS"]
    for col in candidates:
        if col in df.columns:
            return col
    for col in df.columns:
        normalized = str(col).replace("-", "").replace("_", "").replace(" ", "").lower()
        if "birads" in normalized:
            return str(col)
    raise ValueError("questionnaire.xlsx 中未找到 BI-RADS 列。")


def build_truth_table(questionnaire_path: Path) -> pd.DataFrame:
    questionnaire_df = pd.read_excel(questionnaire_path)
    if "id" not in questionnaire_df.columns or "original" not in questionnaire_df.columns:
        raise ValueError("questionnaire.xlsx 必须包含 id 和 original 列。")
    birads_col = find_birads_column(questionnaire_df)
    questionnaire_df["id"] = pd.to_numeric(questionnaire_df["id"], errors="coerce").astype("Int64")
    questionnaire_df["truth_diagnosis"] = questionnaire_df["original"].apply(parse_truth_diagnosis)
    questionnaire_df["truth_birads_std"] = questionnaire_df[birads_col].apply(normalize_birads)
    questionnaire_df["truth_birads_score"] = questionnaire_df["truth_birads_std"].apply(birads_score)
    return questionnaire_df[["id", "truth_diagnosis", "truth_birads_std", "truth_birads_score"]].drop_duplicates(subset=["id"])


def discover_latest_csv(doctor_dir: Path, mode: str) -> Optional[Path]:
    files = sorted(
        [p for p in doctor_dir.glob(f"survey_results_{mode}_*.csv") if p.is_file()],
        key=lambda x: x.stat().st_mtime,
        reverse=True,
    )
    return files[0] if files else None


def load_mode_data(file_path: Path, doctor_id: str, mode: str) -> pd.DataFrame:
    df = read_csv_fallback(file_path)
    df = ensure_columns(df, ["id", "diagnosis", "birads", "time_taken", "time_token", "q1", "q2", "q3", "q4", "q5"])
    if "id" not in df.columns:
        raise ValueError(f"{file_path} 缺少 id 列。")
    # NOTE: build index/rows first, then assign scalar columns; otherwise scalar assignment on
    # an empty DataFrame will stay empty and become all-NA after later row expansion.
    out = pd.DataFrame({"id": pd.to_numeric(df["id"], errors="coerce").astype("Int64")})
    out["doctor_id"] = doctor_id
    out["mode"] = mode
    out["diagnosis_std"] = df["diagnosis"].apply(normalize_diagnosis)
    out["birads_std"] = df["birads"].apply(normalize_birads)
    out["birads_score"] = out["birads_std"].apply(birads_score)
    time_taken = pd.to_numeric(df["time_taken"], errors="coerce")
    time_token = pd.to_numeric(df["time_token"], errors="coerce")
    out["time_seconds"] = time_taken.where(time_taken.notna(), time_token)
    for q in ["q1", "q2", "q3", "q4", "q5"]:
        out[q] = pd.to_numeric(df[q], errors="coerce")
    return out.dropna(subset=["id"]).copy()


def load_analysis_table(subs_dir: Path, questionnaire_path: Path) -> pd.DataFrame:
    frames = []
    for group_key, doctors in GROUP_DOCTORS.items():
        for doctor_id in doctors:
            doctor_dir = subs_dir / doctor_id
            if not doctor_dir.exists():
                continue
            for mode in MODES:
                csv_path = discover_latest_csv(doctor_dir, mode=mode)
                if csv_path is None:
                    continue
                mode_df = load_mode_data(csv_path, doctor_id=doctor_id, mode=mode)
                mode_df["group"] = group_key
                frames.append(mode_df)
    if not frames:
        raise RuntimeError("未读取到分组医生数据。")
    long_df = pd.concat(frames, ignore_index=True)
    truth_df = build_truth_table(questionnaire_path)
    final_df = long_df.merge(truth_df, on="id", how="left")
    return final_df


def diagnosis_to_binary(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series.map({"benign": 0, "malignant": 1}), errors="coerce")


def birads_to_binary(series: pd.Series) -> pd.Series:
    mapping = {"3": 0, "4A": 0, "4B": 1, "4C": 1, "5": 1, "6": 1}
    return pd.to_numeric(series.map(mapping), errors="coerce")


def build_roc(y_true: pd.Series, y_score: pd.Series) -> tuple[np.ndarray, np.ndarray, float, int]:
    valid = pd.DataFrame({"y_true": y_true, "y_score": y_score}).dropna()
    n_used = int(len(valid))
    if n_used == 0 or valid["y_true"].nunique() < 2:
        return np.array([0.0, 1.0]), np.array([0.0, 1.0]), np.nan, n_used
    fpr, tpr, _ = roc_curve(valid["y_true"], valid["y_score"])
    return fpr, tpr, float(auc(fpr, tpr)), n_used


def bootstrap_auc_ci(y_true: pd.Series, y_score: pd.Series, n_bootstrap: int, seed: int) -> tuple[float, float, float, int]:
    valid = pd.DataFrame({"y_true": y_true, "y_score": y_score}).dropna()
    n_valid = int(len(valid))
    if n_valid == 0 or valid["y_true"].nunique() < 2:
        return np.nan, np.nan, np.nan, n_valid
    fpr, tpr, _ = roc_curve(valid["y_true"], valid["y_score"])
    auc_val = float(auc(fpr, tpr))
    rng = np.random.default_rng(seed)
    idx = np.arange(n_valid)
    samples = []
    y_true_np = valid["y_true"].to_numpy()
    y_score_np = valid["y_score"].to_numpy()
    for _ in range(n_bootstrap):
        sample_idx = rng.choice(idx, size=n_valid, replace=True)
        y_t = y_true_np[sample_idx]
        y_s = y_score_np[sample_idx]
        if len(np.unique(y_t)) < 2:
            continue
        fpr_s, tpr_s, _ = roc_curve(y_t, y_s)
        samples.append(float(auc(fpr_s, tpr_s)))
    if not samples:
        return auc_val, np.nan, np.nan, n_valid
    return auc_val, float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975)), n_valid


def bootstrap_mean_ci(values: list[float], n_bootstrap: int, seed: int) -> tuple[float, float, float]:
    valid = np.asarray([v for v in values if pd.notna(v)], dtype=float)
    if valid.size == 0:
        return np.nan, np.nan, np.nan
    mean_val = float(np.mean(valid))
    if valid.size == 1:
        return mean_val, np.nan, np.nan
    rng = np.random.default_rng(seed)
    idx = np.arange(valid.size)
    samples = []
    for _ in range(n_bootstrap):
        sample_idx = rng.choice(idx, size=valid.size, replace=True)
        samples.append(float(np.mean(valid[sample_idx])))
    return mean_val, float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))


def metrics_binary(y_true: pd.Series, y_pred: pd.Series) -> dict:
    valid = pd.DataFrame({"y_true": y_true, "y_pred": y_pred}).dropna()
    if valid.empty:
        return {
            "n_used": 0,
            "accuracy": np.nan,
            "precision": np.nan,
            "balanced_accuracy": np.nan,
            "f1_score": np.nan,
            "specificity": np.nan,
            "sensitivity": np.nan,
            "kappa": np.nan,
            "weighted_kappa": np.nan,
        }
    cm = confusion_matrix(valid["y_true"], valid["y_pred"], labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    n = int(tn + fp + fn + tp)
    return {
        "n_used": n,
        "accuracy": float((tp + tn) / n) if n > 0 else np.nan,
        "precision": float(precision_score(valid["y_true"], valid["y_pred"], average="weighted", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(valid["y_true"], valid["y_pred"])),
        # Report malignant-class F1 only, treating malignant=1 as the positive class.
        "f1_score": float(f1_score(valid["y_true"], valid["y_pred"], pos_label=1, average="binary", zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) > 0 else np.nan,
        "sensitivity": float(tp / (tp + fn)) if (tp + fn) > 0 else np.nan,
        "kappa": float(cohen_kappa_score(valid["y_true"], valid["y_pred"])),
        "weighted_kappa": float(cohen_kappa_score(valid["y_true"], valid["y_pred"], weights="quadratic")),
    }


def metrics_birads(y_true: pd.Series, y_pred: pd.Series) -> dict:
    valid = pd.DataFrame({"y_true": y_true, "y_pred": y_pred}).dropna()
    valid = valid[valid["y_true"].isin(BIRADS_LABELS) & valid["y_pred"].isin(BIRADS_LABELS)]
    if valid.empty:
        return {
            "n_used": 0,
            "accuracy": np.nan,
            "precision": np.nan,
            "balanced_accuracy": np.nan,
            "f1_score": np.nan,
            "specificity": np.nan,
            "sensitivity": np.nan,
            "kappa": np.nan,
            "weighted_kappa": np.nan,
        }
    return {
        "n_used": int(len(valid)),
        "accuracy": float((valid["y_true"] == valid["y_pred"]).mean()),
        "precision": float(precision_score(valid["y_true"], valid["y_pred"], average="weighted", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(valid["y_true"], valid["y_pred"])),
        "f1_score": float(f1_score(valid["y_true"], valid["y_pred"], average="weighted", zero_division=0)),
        "specificity": np.nan,
        "sensitivity": np.nan,
        "kappa": float(cohen_kappa_score(valid["y_true"], valid["y_pred"])),
        "weighted_kappa": float(cohen_kappa_score(valid["y_true"], valid["y_pred"], weights="quadratic")),
    }


def plot_confusion_binary(y_true: pd.Series, y_pred: pd.Series, title: str, save_path: Path) -> None:
    valid = pd.DataFrame({"y_true": y_true, "y_pred": y_pred}).dropna()
    if valid.empty:
        return
    cm = confusion_matrix(valid["y_true"], valid["y_pred"], labels=[0, 1], normalize="true")
    fig, ax = plt.subplots(figsize=(5.0, 4.4))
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
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    style_axis(ax)
    fig.tight_layout()
    fig.savefig(save_path, dpi=600, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_birads(y_true: pd.Series, y_pred: pd.Series, title: str, save_path: Path) -> None:
    valid = pd.DataFrame({"y_true": y_true, "y_pred": y_pred}).dropna()
    valid = valid[valid["y_true"].isin(BIRADS_LABELS) & valid["y_pred"].isin(BIRADS_LABELS)]
    if valid.empty:
        return
    cm = confusion_matrix(valid["y_true"], valid["y_pred"], labels=BIRADS_LABELS, normalize="true")
    fig, ax = plt.subplots(figsize=(6.0, 5.0))
    sns.heatmap(
        cm,
        annot=True,
        fmt=".2f",
        cmap="GnBu",
        cbar=False,
        vmin=0.0,
        vmax=1.0,
        xticklabels=BIRADS_LABELS,
        yticklabels=BIRADS_LABELS,
        ax=ax,
    )
    ax.set_xlabel("Predicted BI-RADS")
    ax.set_ylabel("True BI-RADS")
    ax.set_title(title)
    style_axis(ax)
    fig.tight_layout()
    fig.savefig(save_path, dpi=600, bbox_inches="tight")
    plt.close(fig)


def plot_roc(curves: list[dict], title: str, save_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 6))
    for item in curves:
        label = item["label"]
        if pd.notna(item.get("auc", np.nan)):
            ci_low = item.get("auc_ci_low", np.nan)
            ci_high = item.get("auc_ci_high", np.nan)
            if pd.notna(ci_low) and pd.notna(ci_high):
                label = f"{label} (AUC={item['auc']:.3f}, 95%CI {ci_low:.3f}-{ci_high:.3f})"
            else:
                label = f"{label} (AUC={item['auc']:.3f})"
        ax.plot(item["fpr"], item["tpr"], lw=2.4, label=label)
    ax.plot([0, 1], [0, 1], linestyle="--", color="black", lw=1.6, label="Reference")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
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
    fig.savefig(save_path, dpi=600, bbox_inches="tight")
    plt.close(fig)


def load_model_birads_curve(
    model_csv_path: Path,
    truth_df: pd.DataFrame,
    n_bootstrap: int,
    seed: int,
) -> dict:
    if not model_csv_path.exists():
        return {}
    model_df = read_csv_fallback(model_csv_path)
    required = {"id", "predict"}
    if not required.issubset(set(model_df.columns)):
        return {}
    model_df["id"] = pd.to_numeric(model_df["id"], errors="coerce").astype("Int64")
    model_df = model_df.merge(truth_df[["id", "truth_diagnosis"]], on="id", how="left")
    model_df["predict_std"] = model_df["predict"].apply(normalize_birads)
    model_df["predict_score"] = model_df["predict_std"].apply(birads_score)
    y_true = diagnosis_to_binary(model_df["truth_diagnosis"])
    y_score = pd.to_numeric(model_df["predict_score"], errors="coerce")
    fpr, tpr, auc_val, n_used = build_roc(y_true, y_score)
    auc_val, ci_low, ci_high, _ = bootstrap_auc_ci(y_true, y_score, n_bootstrap=n_bootstrap, seed=seed)
    return {
        "label": "BUS-CoTD",
        "fpr": fpr,
        "tpr": tpr,
        "auc": auc_val,
        "auc_ci_low": ci_low,
        "auc_ci_high": ci_high,
        "n_used": n_used,
    }


def plot_birads_mode_compare_with_model(
    df: pd.DataFrame,
    out_dir: Path,
    model_curve: dict,
    n_bootstrap: int,
    seed: int,
) -> pd.DataFrame:
    rows = []
    for group_key in GROUP_DOCTORS:
        group_dir = out_dir / "groups" / group_key
        group_dir.mkdir(parents=True, exist_ok=True)
        curves = []
        for mode in MODES:
            mdf = df[(df["group"] == group_key) & (df["mode"] == mode)].copy()
            if mdf.empty:
                continue
            y_true = diagnosis_to_binary(mdf["truth_diagnosis"])
            y_score = pd.to_numeric(mdf["birads_score"], errors="coerce")
            fpr, tpr, auc_val, n_used = build_roc(y_true, y_score)
            auc_val, ci_low, ci_high, _ = bootstrap_auc_ci(y_true, y_score, n_bootstrap=n_bootstrap, seed=seed)
            curves.append(
                {
                    "label": mode.capitalize(),
                    "fpr": fpr,
                    "tpr": tpr,
                    "auc": auc_val,
                    "auc_ci_low": ci_low,
                    "auc_ci_high": ci_high,
                }
            )
            rows.append(
                {
                    "scope": group_key,
                    "scope_name": GROUP_NAME_EN[group_key],
                    "source": mode,
                    "auc": auc_val,
                    "auc_ci_low": ci_low,
                    "auc_ci_high": ci_high,
                    "n_used": n_used,
                }
            )
        if model_curve:
            curves.append(model_curve)
            rows.append(
                {
                    "scope": group_key,
                    "scope_name": GROUP_NAME_EN[group_key],
                    "source": "model_internvl3",
                    "auc": model_curve.get("auc", np.nan),
                    "auc_ci_low": model_curve.get("auc_ci_low", np.nan),
                    "auc_ci_high": model_curve.get("auc_ci_high", np.nan),
                    "n_used": model_curve.get("n_used", np.nan),
                }
            )
        if curves:
            plot_roc(
                curves,
                title=f"{GROUP_NAME_EN[group_key]} BI-RADS ROC: Independent vs Assisted vs BUS-CoTD",
                save_path=group_dir / "birads_roc_compare_modes_with_model.png",
            )

    # Overall comparison chart
    overall_curves = []
    for mode in MODES:
        mdf = df[df["mode"] == mode].copy()
        if mdf.empty:
            continue
        y_true = diagnosis_to_binary(mdf["truth_diagnosis"])
        y_score = pd.to_numeric(mdf["birads_score"], errors="coerce")
        fpr, tpr, auc_val, n_used = build_roc(y_true, y_score)
        auc_val, ci_low, ci_high, _ = bootstrap_auc_ci(y_true, y_score, n_bootstrap=n_bootstrap, seed=seed)
        overall_curves.append(
            {
                "label": mode.capitalize(),
                "fpr": fpr,
                "tpr": tpr,
                "auc": auc_val,
                "auc_ci_low": ci_low,
                "auc_ci_high": ci_high,
            }
        )
        rows.append(
            {
                "scope": "overall",
                "scope_name": "Overall",
                "source": mode,
                "auc": auc_val,
                "auc_ci_low": ci_low,
                "auc_ci_high": ci_high,
                "n_used": n_used,
            }
        )
    if model_curve:
        overall_curves.append(model_curve)
        rows.append(
            {
                "scope": "overall",
                "scope_name": "Overall",
                "source": "model_internvl3",
                "auc": model_curve.get("auc", np.nan),
                "auc_ci_low": model_curve.get("auc_ci_low", np.nan),
                "auc_ci_high": model_curve.get("auc_ci_high", np.nan),
                "n_used": model_curve.get("n_used", np.nan),
            }
        )
    if overall_curves:
        plot_roc(
            overall_curves,
            title="Overall BI-RADS ROC: Independent vs Assisted vs BUS-CoTD",
            save_path=out_dir / "birads_roc_compare_modes_with_model_overall.png",
        )
    return pd.DataFrame(rows)


def permutation_auc_paired(y_true: pd.Series, score_a: pd.Series, score_b: pd.Series, n_permute: int, seed: int) -> tuple[float, float, int]:
    valid = pd.DataFrame({"y_true": y_true, "a": score_a, "b": score_b}).dropna()
    n_valid = int(len(valid))
    if n_valid == 0 or valid["y_true"].nunique() < 2:
        return np.nan, np.nan, n_valid
    y = valid["y_true"].to_numpy()
    a = valid["a"].to_numpy(dtype=float)
    b = valid["b"].to_numpy(dtype=float)
    fpr_a, tpr_a, _ = roc_curve(y, a)
    fpr_b, tpr_b, _ = roc_curve(y, b)
    obs_diff = float(auc(fpr_b, tpr_b) - auc(fpr_a, tpr_a))
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_permute):
        swap = rng.integers(0, 2, size=n_valid).astype(bool)
        a_p = np.where(swap, b, a)
        b_p = np.where(swap, a, b)
        fpr_pa, tpr_pa, _ = roc_curve(y, a_p)
        fpr_pb, tpr_pb, _ = roc_curve(y, b_p)
        diffs.append(float(auc(fpr_pb, tpr_pb) - auc(fpr_pa, tpr_pa)))
    p_val = float((np.sum(np.abs(diffs) >= abs(obs_diff)) + 1) / (len(diffs) + 1))
    return obs_diff, p_val, n_valid


def permutation_auc_unpaired(
    y_true_a: pd.Series,
    score_a: pd.Series,
    y_true_b: pd.Series,
    score_b: pd.Series,
    n_permute: int,
    seed: int,
) -> tuple[float, float, int, int]:
    a_df = pd.DataFrame({"y_true": y_true_a, "score": score_a}).dropna()
    b_df = pd.DataFrame({"y_true": y_true_b, "score": score_b}).dropna()
    n_a = int(len(a_df))
    n_b = int(len(b_df))
    if n_a == 0 or n_b == 0:
        return np.nan, np.nan, n_a, n_b
    if a_df["y_true"].nunique() < 2 or b_df["y_true"].nunique() < 2:
        return np.nan, np.nan, n_a, n_b
    fpr_a, tpr_a, _ = roc_curve(a_df["y_true"], a_df["score"])
    fpr_b, tpr_b, _ = roc_curve(b_df["y_true"], b_df["score"])
    obs_diff = float(auc(fpr_a, tpr_a) - auc(fpr_b, tpr_b))
    merged = pd.concat(
        [
            pd.DataFrame({"y_true": a_df["y_true"].to_numpy(), "score": a_df["score"].to_numpy(), "grp": 0}),
            pd.DataFrame({"y_true": b_df["y_true"].to_numpy(), "score": b_df["score"].to_numpy(), "grp": 1}),
        ],
        ignore_index=True,
    )
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_permute):
        perm_grp = rng.permutation(merged["grp"].to_numpy())
        pa = merged[perm_grp == 0]
        pb = merged[perm_grp == 1]
        if len(pa) == 0 or len(pb) == 0:
            continue
        if pa["y_true"].nunique() < 2 or pb["y_true"].nunique() < 2:
            continue
        fpr_pa, tpr_pa, _ = roc_curve(pa["y_true"], pa["score"])
        fpr_pb, tpr_pb, _ = roc_curve(pb["y_true"], pb["score"])
        diffs.append(float(auc(fpr_pa, tpr_pa) - auc(fpr_pb, tpr_pb)))
    if not diffs:
        return obs_diff, np.nan, n_a, n_b
    p_val = float((np.sum(np.abs(diffs) >= abs(obs_diff)) + 1) / (len(diffs) + 1))
    return obs_diff, p_val, n_a, n_b


def permutation_paired_diff(values_a: np.ndarray, values_b: np.ndarray, n_permute: int, seed: int) -> tuple[float, float, int]:
    mask = np.isfinite(values_a) & np.isfinite(values_b)
    a = values_a[mask]
    b = values_b[mask]
    n = int(a.size)
    if n == 0:
        return np.nan, np.nan, n
    obs = float(np.mean(b - a))
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_permute):
        swap = rng.integers(0, 2, size=n).astype(bool)
        pa = np.where(swap, b, a)
        pb = np.where(swap, a, b)
        diffs.append(float(np.mean(pb - pa)))
    p_val = float((np.sum(np.abs(diffs) >= abs(obs)) + 1) / (len(diffs) + 1))
    return obs, p_val, n


def _chi_square_from_table(table: pd.DataFrame) -> tuple[float, float, int, float]:
    arr = table.to_numpy(dtype=float)
    if arr.size == 0 or arr.shape[0] < 2 or arr.shape[1] < 2:
        return np.nan, np.nan, 0, np.nan
    if np.any(arr.sum(axis=0) == 0) or np.any(arr.sum(axis=1) == 0):
        return np.nan, np.nan, 0, np.nan
    chi2_stat, p_value, dof, expected = chi2_contingency(arr, correction=False)
    min_expected = float(np.min(expected)) if expected.size > 0 else np.nan
    return float(chi2_stat), float(p_value), int(dof), min_expected


def _mcnemar_from_binary(a: pd.Series, b: pd.Series) -> tuple[float, float, int, int, int]:
    valid = pd.DataFrame({"a": a, "b": b}).dropna()
    if valid.empty:
        return np.nan, np.nan, 0, 0, 0
    a_np = pd.to_numeric(valid["a"], errors="coerce").to_numpy()
    b_np = pd.to_numeric(valid["b"], errors="coerce").to_numpy()
    keep = np.isfinite(a_np) & np.isfinite(b_np)
    a_bin = a_np[keep].astype(int)
    b_bin = b_np[keep].astype(int)
    if a_bin.size == 0:
        return np.nan, np.nan, 0, 0, 0
    b_count = int(np.sum((a_bin == 0) & (b_bin == 1)))
    c_count = int(np.sum((a_bin == 1) & (b_bin == 0)))
    discordant = b_count + c_count
    if discordant == 0:
        return 0.0, 1.0, int(a_bin.size), b_count, c_count
    # Exact two-sided McNemar p-value via binomial test on discordant pairs.
    p_value = float(binomtest(min(b_count, c_count), n=discordant, p=0.5, alternative="two-sided").pvalue)
    stat = float((abs(b_count - c_count) - 1) ** 2 / discordant)
    return stat, p_value, int(a_bin.size), b_count, c_count


def _bowker_symmetry_test(table: pd.DataFrame) -> tuple[float, float, int]:
    arr = table.to_numpy(dtype=float)
    if arr.size == 0 or arr.shape[0] != arr.shape[1]:
        return np.nan, np.nan, 0
    stat = 0.0
    dof = 0
    k = arr.shape[0]
    for i in range(k):
        for j in range(i + 1, k):
            nij = arr[i, j]
            nji = arr[j, i]
            denom = nij + nji
            if denom <= 0:
                continue
            stat += (nij - nji) ** 2 / denom
            dof += 1
    if dof == 0:
        return np.nan, np.nan, 0
    p_value = float(chi2.sf(stat, dof))
    return float(stat), p_value, int(dof)


def run_supplementary_categorical_tests(df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    # Unpaired between-group distribution tests (Pearson chi-square).
    for task in ["diagnosis", "birads"]:
        pred_col = "diagnosis_std" if task == "diagnosis" else "birads_std"
        categories = ["benign", "malignant"] if task == "diagnosis" else BIRADS_LABELS
        for mode in MODES:
            for g1, g2 in combinations(list(GROUP_DOCTORS.keys()), 2):
                sdf = df[(df["mode"] == mode) & (df["group"].isin([g1, g2]))][["group", pred_col]].copy()
                sdf = sdf[sdf[pred_col].isin(categories)]
                table = pd.crosstab(sdf["group"], sdf[pred_col]).reindex(index=[g1, g2], columns=categories, fill_value=0)
                chi2_stat, p_value, dof, min_expected = _chi_square_from_table(table)
                rows.append(
                    {
                        "comparison_type": "between_groups_same_mode_distribution_chi2",
                        "task": task,
                        "mode": mode,
                        "group_a": g1,
                        "group_b": g2,
                        "test": "pearson_chi_square",
                        "statistic": chi2_stat,
                        "dof": dof,
                        "p_value": p_value,
                        "min_expected_count": min_expected,
                        "n_group_a": int(table.loc[g1].sum()) if g1 in table.index else 0,
                        "n_group_b": int(table.loc[g2].sum()) if g2 in table.index else 0,
                    }
                )

    # Paired within-group tests for independent vs assisted.
    for group_key in GROUP_DOCTORS:
        gdf = df[df["group"] == group_key].copy()
        ind = gdf[gdf["mode"] == "independent"][["doctor_id", "id", "diagnosis_std", "birads_std"]].copy()
        ast = gdf[gdf["mode"] == "assisted"][["doctor_id", "id", "diagnosis_std", "birads_std"]].copy()
        merged = ind.merge(ast, on=["doctor_id", "id"], how="inner", suffixes=("_ind", "_ast"))

        # Diagnosis: binary paired comparison by McNemar.
        stat, p_value, n_used, n_01, n_10 = _mcnemar_from_binary(
            diagnosis_to_binary(merged["diagnosis_std_ind"]),
            diagnosis_to_binary(merged["diagnosis_std_ast"]),
        )
        rows.append(
            {
                "comparison_type": "within_group_independent_vs_assisted_paired",
                "task": "diagnosis",
                "mode": "paired",
                "group_a": group_key,
                "group_b": group_key,
                "test": "mcnemar_exact",
                "statistic": stat,
                "dof": 1,
                "p_value": p_value,
                "min_expected_count": np.nan,
                "n_group_a": n_used,
                "n_group_b": n_used,
                "discordant_0_to_1": n_01,
                "discordant_1_to_0": n_10,
            }
        )

        # BI-RADS: multiclass paired symmetry test by Bowker.
        bdf = merged[["birads_std_ind", "birads_std_ast"]].copy()
        bdf = bdf[bdf["birads_std_ind"].isin(BIRADS_LABELS) & bdf["birads_std_ast"].isin(BIRADS_LABELS)]
        table = pd.crosstab(bdf["birads_std_ind"], bdf["birads_std_ast"]).reindex(
            index=BIRADS_LABELS, columns=BIRADS_LABELS, fill_value=0
        )
        stat, p_value, dof = _bowker_symmetry_test(table)
        rows.append(
            {
                "comparison_type": "within_group_independent_vs_assisted_paired",
                "task": "birads",
                "mode": "paired",
                "group_a": group_key,
                "group_b": group_key,
                "test": "bowker_symmetry",
                "statistic": stat,
                "dof": dof,
                "p_value": p_value,
                "min_expected_count": np.nan,
                "n_group_a": int(len(bdf)),
                "n_group_b": int(len(bdf)),
            }
        )
    return pd.DataFrame(rows)


def group_doctor_level_metrics(df: pd.DataFrame, n_bootstrap: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    doctor_rows = []
    group_rows = []
    metric_keys = ["accuracy", "precision", "balanced_accuracy", "f1_score", "specificity", "sensitivity", "kappa", "weighted_kappa", "auc"]
    for group_key in GROUP_DOCTORS:
        for mode in MODES:
            for task in ["diagnosis", "birads"]:
                task_rows = []
                doctors = sorted(df[df["group"] == group_key]["doctor_id"].dropna().unique().tolist())
                for doctor_id in doctors:
                    ddf = df[(df["group"] == group_key) & (df["doctor_id"] == doctor_id) & (df["mode"] == mode)].copy()
                    if ddf.empty:
                        continue
                    y_true_diag = diagnosis_to_binary(ddf["truth_diagnosis"])
                    if task == "diagnosis":
                        y_pred = diagnosis_to_binary(ddf["diagnosis_std"])
                        metrics = metrics_binary(y_true_diag, y_pred)
                        _, _, auc_val, _ = build_roc(y_true_diag, y_pred)
                    else:
                        y_pred = ddf["birads_std"]
                        metrics = metrics_birads(ddf["truth_birads_std"], y_pred)
                        _, _, auc_val, _ = build_roc(y_true_diag, pd.to_numeric(ddf["birads_score"], errors="coerce"))
                    row = {
                        "group": group_key,
                        "group_zh": GROUP_NAME_ZH[group_key],
                        "doctor_id": doctor_id,
                        "mode": mode,
                        "task": task,
                        **metrics,
                        "auc": auc_val,
                    }
                    doctor_rows.append(row)
                    task_rows.append(row)
                if not task_rows:
                    continue
                for key in metric_keys:
                    values = [r.get(key, np.nan) for r in task_rows]
                    mean_v, low_v, high_v = bootstrap_mean_ci(values, n_bootstrap=n_bootstrap, seed=seed)
                    group_rows.append(
                        {
                            "group": group_key,
                            "group_zh": GROUP_NAME_ZH[group_key],
                            "mode": mode,
                            "task": task,
                            "metric": key,
                            "mean": mean_v,
                            "ci_low": low_v,
                            "ci_high": high_v,
                            "n_doctors": len(task_rows),
                        }
                    )
    return pd.DataFrame(doctor_rows), pd.DataFrame(group_rows)


def plot_group_outputs(df: pd.DataFrame, out_dir: Path, n_bootstrap: int, seed: int) -> pd.DataFrame:
    roc_rows = []
    for group_key in GROUP_DOCTORS:
        group_dir = out_dir / "groups" / group_key
        group_dir.mkdir(parents=True, exist_ok=True)
        for mode in MODES:
            mode_df = df[(df["group"] == group_key) & (df["mode"] == mode)].copy()
            if mode_df.empty:
                continue
            y_true_diag = diagnosis_to_binary(mode_df["truth_diagnosis"])
            y_pred_diag = diagnosis_to_binary(mode_df["diagnosis_std"])
            plot_confusion_binary(
                y_true_diag,
                y_pred_diag,
                title=f"{GROUP_NAME_EN[group_key]} {mode.capitalize()} Diagnosis Confusion Matrix",
                save_path=group_dir / f"diagnosis_confusion_{mode}.png",
            )
            plot_confusion_birads(
                mode_df["truth_birads_std"],
                mode_df["birads_std"],
                title=f"{GROUP_NAME_EN[group_key]} {mode.capitalize()} BI-RADS Confusion Matrix",
                save_path=group_dir / f"birads_confusion_{mode}.png",
            )
            fpr_d, tpr_d, auc_d, n_d = build_roc(y_true_diag, y_pred_diag)
            auc_d, ci_d_low, ci_d_high, _ = bootstrap_auc_ci(y_true_diag, y_pred_diag, n_bootstrap=n_bootstrap, seed=seed)
            plot_roc(
                [{"label": GROUP_NAME_EN[group_key], "fpr": fpr_d, "tpr": tpr_d, "auc": auc_d, "auc_ci_low": ci_d_low, "auc_ci_high": ci_d_high}],
                title=f"{GROUP_NAME_EN[group_key]} {mode.capitalize()} Diagnosis ROC",
                save_path=group_dir / f"diagnosis_roc_{mode}.png",
            )
            roc_rows.append(
                {
                    "group": group_key,
                    "group_zh": GROUP_NAME_ZH[group_key],
                    "mode": mode,
                    "task": "diagnosis",
                    "auc": auc_d,
                    "auc_ci_low": ci_d_low,
                    "auc_ci_high": ci_d_high,
                    "n_used": n_d,
                }
            )
            fpr_b, tpr_b, auc_b, n_b = build_roc(y_true_diag, pd.to_numeric(mode_df["birads_score"], errors="coerce"))
            auc_b, ci_b_low, ci_b_high, _ = bootstrap_auc_ci(y_true_diag, pd.to_numeric(mode_df["birads_score"], errors="coerce"), n_bootstrap=n_bootstrap, seed=seed)
            plot_roc(
                [{"label": GROUP_NAME_EN[group_key], "fpr": fpr_b, "tpr": tpr_b, "auc": auc_b, "auc_ci_low": ci_b_low, "auc_ci_high": ci_b_high}],
                title=f"{GROUP_NAME_EN[group_key]} {mode.capitalize()} BI-RADS ROC",
                save_path=group_dir / f"birads_roc_{mode}.png",
            )
            roc_rows.append(
                {
                    "group": group_key,
                    "group_zh": GROUP_NAME_ZH[group_key],
                    "mode": mode,
                    "task": "birads",
                    "auc": auc_b,
                    "auc_ci_low": ci_b_low,
                    "auc_ci_high": ci_b_high,
                    "n_used": n_b,
                }
            )
    return pd.DataFrame(roc_rows)


def run_group_auc_tests(df: pd.DataFrame, n_permute: int, seed: int) -> pd.DataFrame:
    rows = []
    for task in ["diagnosis", "birads"]:
        for mode in MODES:
            for g1, g2 in combinations(list(GROUP_DOCTORS.keys()), 2):
                d1 = df[(df["group"] == g1) & (df["mode"] == mode)].copy()
                d2 = df[(df["group"] == g2) & (df["mode"] == mode)].copy()
                y1 = diagnosis_to_binary(d1["truth_diagnosis"])
                y2 = diagnosis_to_binary(d2["truth_diagnosis"])
                if task == "diagnosis":
                    s1 = diagnosis_to_binary(d1["diagnosis_std"])
                    s2 = diagnosis_to_binary(d2["diagnosis_std"])
                else:
                    s1 = pd.to_numeric(d1["birads_score"], errors="coerce")
                    s2 = pd.to_numeric(d2["birads_score"], errors="coerce")
                diff, p_val, n1, n2 = permutation_auc_unpaired(y1, s1, y2, s2, n_permute=n_permute, seed=seed)
                rows.append(
                    {
                        "comparison_type": "between_groups_same_mode",
                        "task": task,
                        "mode": mode,
                        "group_a": g1,
                        "group_b": g2,
                        "auc_diff_a_minus_b": diff,
                        "p_value": p_val,
                        "n_group_a": n1,
                        "n_group_b": n2,
                    }
                )
    for group_key in GROUP_DOCTORS:
        gdf = df[df["group"] == group_key].copy()
        for task in ["diagnosis", "birads"]:
            ind = gdf[gdf["mode"] == "independent"][["doctor_id", "id", "truth_diagnosis", "diagnosis_std", "birads_score"]].copy()
            ast = gdf[gdf["mode"] == "assisted"][["doctor_id", "id", "truth_diagnosis", "diagnosis_std", "birads_score"]].copy()
            merged = ind.merge(ast, on=["doctor_id", "id"], how="inner", suffixes=("_ind", "_ast"))
            if merged.empty:
                rows.append(
                    {
                        "comparison_type": "within_group_independent_vs_assisted",
                        "task": task,
                        "mode": "paired",
                        "group_a": group_key,
                        "group_b": group_key,
                        "auc_diff_assisted_minus_independent": np.nan,
                        "p_value": np.nan,
                        "n_group_a": 0,
                        "n_group_b": 0,
                    }
                )
                continue
            truth = diagnosis_to_binary(merged["truth_diagnosis_ind"])
            if task == "diagnosis":
                s_ind = diagnosis_to_binary(merged["diagnosis_std_ind"])
                s_ast = diagnosis_to_binary(merged["diagnosis_std_ast"])
            else:
                s_ind = pd.to_numeric(merged["birads_score_ind"], errors="coerce")
                s_ast = pd.to_numeric(merged["birads_score_ast"], errors="coerce")
            diff, p_val, n_used = permutation_auc_paired(truth, s_ind, s_ast, n_permute=n_permute, seed=seed)
            rows.append(
                {
                    "comparison_type": "within_group_independent_vs_assisted",
                    "task": task,
                    "mode": "paired",
                    "group_a": group_key,
                    "group_b": group_key,
                    "auc_diff_assisted_minus_independent": diff,
                    "p_value": p_val,
                    "n_group_a": n_used,
                    "n_group_b": n_used,
                }
            )
    return pd.DataFrame(rows)


def analyze_4a_4b(df: pd.DataFrame, out_dir: Path, n_bootstrap: int, n_permute: int, seed: int) -> pd.DataFrame:
    rows = []
    per_doctor = []
    for group_key in GROUP_DOCTORS:
        for doctor_id in GROUP_DOCTORS[group_key]:
            ddf = df[(df["group"] == group_key) & (df["doctor_id"] == doctor_id)].copy()
            if ddf.empty:
                continue
            for mode in MODES:
                mdf = ddf[ddf["mode"] == mode]
                per_doctor.append(
                    {
                        "group": group_key,
                        "group_zh": GROUP_NAME_ZH[group_key],
                        "doctor_id": doctor_id,
                        "mode": mode,
                        "count_4A": int((mdf["birads_std"] == "4A").sum()),
                        "count_4B": int((mdf["birads_std"] == "4B").sum()),
                    }
                )
    per_doctor_df = pd.DataFrame(per_doctor)
    if per_doctor_df.empty:
        return pd.DataFrame(
            columns=[
                "group",
                "group_zh",
                "birads_label",
                "stat_type",
                "mode",
                "mean_count_per_doctor",
                "ci_low",
                "ci_high",
                "p_value",
                "n_doctors",
            ]
        )
    per_doctor_df["count_4A_4B"] = per_doctor_df["count_4A"] + per_doctor_df["count_4B"]
    per_doctor_df.to_csv(out_dir / "group_4A_4B_per_doctor.csv", index=False, encoding="utf-8-sig")
    for group_key in GROUP_DOCTORS:
        gdf = per_doctor_df[per_doctor_df["group"] == group_key].copy()
        if gdf.empty:
            continue
        for label in ["4A", "4B"]:
            col = f"count_{label}"
            for mode in MODES:
                vals = gdf[gdf["mode"] == mode][col].astype(float).tolist()
                mean_v, low_v, high_v = bootstrap_mean_ci(vals, n_bootstrap=n_bootstrap, seed=seed)
                rows.append(
                    {
                        "group": group_key,
                        "group_zh": GROUP_NAME_ZH[group_key],
                        "birads_label": label,
                        "stat_type": "mode_mean",
                        "mode": mode,
                        "mean_count_per_doctor": mean_v,
                        "ci_low": low_v,
                        "ci_high": high_v,
                        "p_value": np.nan,
                        "n_doctors": len(vals),
                    }
                )
            pivot = gdf.pivot_table(index="doctor_id", columns="mode", values=col, aggfunc="first").reset_index()
            ind = pd.to_numeric(pivot.get("independent", pd.Series(dtype=float)), errors="coerce").to_numpy(dtype=float)
            ast = pd.to_numeric(pivot.get("assisted", pd.Series(dtype=float)), errors="coerce").to_numpy(dtype=float)
            diff, p_val, n_pair = permutation_paired_diff(ind, ast, n_permute=n_permute, seed=seed)
            rows.append(
                {
                    "group": group_key,
                    "group_zh": GROUP_NAME_ZH[group_key],
                    "birads_label": label,
                    "stat_type": "paired_diff_assisted_minus_independent",
                    "mode": "paired",
                    "mean_count_per_doctor": diff,
                    "ci_low": np.nan,
                    "ci_high": np.nan,
                    "p_value": p_val,
                    "n_doctors": n_pair,
                }
            )

    # Combined 4A+4B summary and test
    combined_rows = []
    for group_key in GROUP_DOCTORS:
        gdf = per_doctor_df[per_doctor_df["group"] == group_key].copy()
        if gdf.empty:
            continue
        for mode in MODES:
            vals = gdf[gdf["mode"] == mode]["count_4A_4B"].astype(float).tolist()
            mean_v, low_v, high_v = bootstrap_mean_ci(vals, n_bootstrap=n_bootstrap, seed=seed)
            combined_rows.append(
                {
                    "group": group_key,
                    "group_zh": GROUP_NAME_ZH[group_key],
                    "stat_type": "mode_mean",
                    "mode": mode,
                    "mean_count_per_doctor": mean_v,
                    "ci_low": low_v,
                    "ci_high": high_v,
                    "p_value": np.nan,
                    "n_doctors": len(vals),
                }
            )
        pivot = gdf.pivot_table(index="doctor_id", columns="mode", values="count_4A_4B", aggfunc="first").reset_index()
        ind = pd.to_numeric(pivot.get("independent", pd.Series(dtype=float)), errors="coerce").to_numpy(dtype=float)
        ast = pd.to_numeric(pivot.get("assisted", pd.Series(dtype=float)), errors="coerce").to_numpy(dtype=float)
        diff, p_val, n_pair = permutation_paired_diff(ind, ast, n_permute=n_permute, seed=seed)
        combined_rows.append(
            {
                "group": group_key,
                "group_zh": GROUP_NAME_ZH[group_key],
                "stat_type": "paired_diff_assisted_minus_independent",
                "mode": "paired",
                "mean_count_per_doctor": diff,
                "ci_low": np.nan,
                "ci_high": np.nan,
                "p_value": p_val,
                "n_doctors": n_pair,
            }
        )
    pd.DataFrame(combined_rows).to_csv(out_dir / "group_4A_4B_combined_stats.csv", index=False, encoding="utf-8-sig")

    # Visualization: mean per doctor counts
    vis_df = pd.DataFrame(rows)
    vis_df = vis_df[(vis_df["stat_type"] == "mode_mean") & (vis_df["birads_label"].isin(["4A", "4B"]))].copy()
    if not vis_df.empty:
        vis_df["group_en"] = vis_df["group"].map(GROUP_NAME_EN)
        comb_vis_df = pd.DataFrame(combined_rows)
        comb_vis_df = comb_vis_df[comb_vis_df["stat_type"] == "mode_mean"].copy()
        comb_vis_df["group_en"] = comb_vis_df["group"].map(GROUP_NAME_EN)
        fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), sharey=False)
        ordered_groups = [GROUP_NAME_EN["high"], GROUP_NAME_EN["low"], GROUP_NAME_EN["primary"]]
        panel_cfg = [
            ("4A", vis_df[vis_df["birads_label"] == "4A"].copy(), "4A Mean Count per Reader"),
            ("4B", vis_df[vis_df["birads_label"] == "4B"].copy(), "4B Mean Count per Reader"),
            ("4A+4B", comb_vis_df.copy(), "4A+4B Mean Count per Reader"),
        ]
        for i, (_, sdf, panel_title) in enumerate(panel_cfg):
            ax = axes[i]
            sns.barplot(
                data=sdf,
                x="group_en",
                y="mean_count_per_doctor",
                hue="mode",
                hue_order=MODES,
                palette=[DISPLAY_MODE_COLORS["independent"], DISPLAY_MODE_COLORS["assisted"]],
                order=ordered_groups,
                ax=ax,
                errorbar=None,
            )
            top_by_group = {}
            value_annotations = []
            for _, r in sdf.iterrows():
                x_base = ordered_groups.index(r["group_en"])
                offset = -0.2 if r["mode"] == "independent" else 0.2
                bar_height = float(r["mean_count_per_doctor"])
                y_top = r["mean_count_per_doctor"]
                if pd.notna(r["ci_low"]) and pd.notna(r["ci_high"]):
                    ax.errorbar(
                        x_base + offset,
                        bar_height,
                        yerr=np.array([[max(0.0, bar_height - float(r["ci_low"]))], [max(0.0, float(r["ci_high"]) - bar_height)]]),
                        fmt="none",
                        ecolor="#555555",
                        elinewidth=1.0,
                        capsize=4,
                        capthick=1.0,
                        zorder=4,
                    )
                    y_top = max(y_top, r["ci_high"])
                value_annotations.append((x_base + offset, float(y_top), bar_height))
                key = r["group"]
                top_by_group[key] = max(top_by_group.get(key, -np.inf), y_top)

            # Keep only bars + CI for cleaner visual style.
            current_y_max = max(top_by_group.values()) if top_by_group else 0.0
            ax.set_ylim(0, current_y_max * 1.16 if current_y_max > 0 else 1.0)
            y_offset = max(0.03, current_y_max * 0.03)
            for x_pos, y_top, bar_height in value_annotations:
                ax.text(
                    x_pos,
                    y_top + y_offset,
                    f"{bar_height:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                )
            ax.set_title(panel_title)
            ax.set_xlabel("")
            ax.set_ylabel("Mean Cases per Reader")
            style_axis(ax)
            for patch in ax.patches:
                patch.set_edgecolor("none")
                patch.set_linewidth(0.0)
        handles, labels = axes[0].get_legend_handles_labels()
        if axes[0].get_legend() is not None:
            axes[0].get_legend().remove()
        if axes[1].get_legend() is not None:
            axes[1].get_legend().remove()
        if axes[2].get_legend() is not None:
            axes[2].get_legend().remove()
        if handles:
            axes[0].legend(handles[:2], ["Independent", "Assisted"], loc="upper left", frameon=False)
        fig.tight_layout()
        fig.savefig(out_dir / "group_4A_4B_mean_compare.png", dpi=600, bbox_inches="tight")
        plt.close(fig)
    return pd.DataFrame(rows)


def _calc_consistency_metrics(sub1_vals: pd.Series, other_vals: pd.Series) -> dict:
    valid = pd.DataFrame({"sub1": sub1_vals, "other": other_vals}).dropna()
    if valid.empty:
        return {"agreement": np.nan, "kappa": np.nan, "weighted_kappa": np.nan, "n_used": 0}
    n = int(len(valid))
    return {
        "agreement": float((valid["sub1"] == valid["other"]).mean()),
        "kappa": float(cohen_kappa_score(valid["sub1"], valid["other"])),
        "weighted_kappa": float(cohen_kappa_score(valid["sub1"], valid["other"], weights="quadratic")),
        "n_used": n,
    }


def _bootstrap_consistency_ci(sub1_vals: pd.Series, other_vals: pd.Series, n_bootstrap: int, seed: int) -> dict:
    valid = pd.DataFrame({"sub1": sub1_vals, "other": other_vals}).dropna()
    n = int(len(valid))
    base = _calc_consistency_metrics(valid["sub1"], valid["other"])
    if n <= 1:
        return {
            "agreement_ci_low": np.nan,
            "agreement_ci_high": np.nan,
            "kappa_ci_low": np.nan,
            "kappa_ci_high": np.nan,
            "weighted_kappa_ci_low": np.nan,
            "weighted_kappa_ci_high": np.nan,
        }
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    samples = {"agreement": [], "kappa": [], "weighted_kappa": []}
    sub1_np = valid["sub1"].to_numpy()
    other_np = valid["other"].to_numpy()
    for _ in range(n_bootstrap):
        s_idx = rng.choice(idx, size=n, replace=True)
        s_sub1 = pd.Series(sub1_np[s_idx])
        s_other = pd.Series(other_np[s_idx])
        m = _calc_consistency_metrics(s_sub1, s_other)
        for key in ["agreement", "kappa", "weighted_kappa"]:
            if pd.notna(m[key]):
                samples[key].append(float(m[key]))
    out = {}
    for key in ["agreement", "kappa", "weighted_kappa"]:
        vals = samples[key]
        if vals:
            out[f"{key}_ci_low"] = float(np.quantile(vals, 0.025))
            out[f"{key}_ci_high"] = float(np.quantile(vals, 0.975))
        else:
            out[f"{key}_ci_low"] = np.nan
            out[f"{key}_ci_high"] = np.nan
    return out


def _metric_from_task(df: pd.DataFrame, task: str, metric: str) -> float:
    if task == "diagnosis":
        sub1 = diagnosis_to_binary(df["sub1_diagnosis_std"])
        other = diagnosis_to_binary(df["other_diagnosis_std"])
    else:
        valid = df[["sub1_birads_std", "other_birads_std"]].copy()
        valid = valid[valid["sub1_birads_std"].isin(BIRADS_LABELS) & valid["other_birads_std"].isin(BIRADS_LABELS)]
        sub1 = valid["sub1_birads_std"]
        other = valid["other_birads_std"]
    m = _calc_consistency_metrics(sub1, other)
    return float(m[metric]) if pd.notna(m[metric]) else np.nan


def _paired_perm_metric_p(df_ind: pd.DataFrame, df_ast: pd.DataFrame, task: str, metric: str, n_permute: int, seed: int) -> tuple[float, float, int]:
    merged = df_ind.merge(df_ast, on="id", how="inner", suffixes=("_ind", "_ast"))
    if merged.empty:
        return np.nan, np.nan, 0
    if task == "diagnosis":
        sub1_ind = diagnosis_to_binary(merged["sub1_diagnosis_std_ind"])
        oth_ind = diagnosis_to_binary(merged["other_diagnosis_std_ind"])
        sub1_ast = diagnosis_to_binary(merged["sub1_diagnosis_std_ast"])
        oth_ast = diagnosis_to_binary(merged["other_diagnosis_std_ast"])
        data = pd.DataFrame({"s1i": sub1_ind, "oi": oth_ind, "s1a": sub1_ast, "oa": oth_ast}).dropna()
    else:
        data = merged[["sub1_birads_std_ind", "other_birads_std_ind", "sub1_birads_std_ast", "other_birads_std_ast"]].copy()
        data = data[
            data["sub1_birads_std_ind"].isin(BIRADS_LABELS)
            & data["other_birads_std_ind"].isin(BIRADS_LABELS)
            & data["sub1_birads_std_ast"].isin(BIRADS_LABELS)
            & data["other_birads_std_ast"].isin(BIRADS_LABELS)
        ]
        data = data.rename(
            columns={
                "sub1_birads_std_ind": "s1i",
                "other_birads_std_ind": "oi",
                "sub1_birads_std_ast": "s1a",
                "other_birads_std_ast": "oa",
            }
        )
    n = int(len(data))
    if n == 0:
        return np.nan, np.nan, 0

    def metric_value(s1: pd.Series, other: pd.Series) -> float:
        m = _calc_consistency_metrics(s1, other)
        return float(m[metric]) if pd.notna(m[metric]) else np.nan

    obs_ind = metric_value(data["s1i"], data["oi"])
    obs_ast = metric_value(data["s1a"], data["oa"])
    if pd.isna(obs_ind) or pd.isna(obs_ast):
        return np.nan, np.nan, n
    obs_diff = float(obs_ast - obs_ind)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_permute):
        swap = rng.integers(0, 2, size=n).astype(bool)
        p_s1i = pd.Series(np.where(swap, data["s1a"], data["s1i"]))
        p_oi = pd.Series(np.where(swap, data["oa"], data["oi"]))
        p_s1a = pd.Series(np.where(swap, data["s1i"], data["s1a"]))
        p_oa = pd.Series(np.where(swap, data["oi"], data["oa"]))
        p_ind = metric_value(p_s1i, p_oi)
        p_ast = metric_value(p_s1a, p_oa)
        if pd.notna(p_ind) and pd.notna(p_ast):
            diffs.append(float(p_ast - p_ind))
    if not diffs:
        return obs_diff, np.nan, n
    p_val = float((np.sum(np.abs(diffs) >= abs(obs_diff)) + 1) / (len(diffs) + 1))
    return obs_diff, p_val, n


def analyze_consistency_vs_sub1(df: pd.DataFrame, out_dir: Path, n_bootstrap: int, n_permute: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    focus_doctors = GROUP_DOCTORS["low"] + GROUP_DOCTORS["primary"]
    rows = []
    sig_rows = []
    for doctor_id in focus_doctors:
        for mode in MODES:
            sub1 = df[(df["doctor_id"] == "sub_1") & (df["mode"] == mode)][["id", "diagnosis_std", "birads_std"]].copy()
            other = df[(df["doctor_id"] == doctor_id) & (df["mode"] == mode)][["id", "diagnosis_std", "birads_std"]].copy()
            pair = sub1.merge(other, on="id", how="inner", suffixes=("_sub1", "_other"))
            if pair.empty:
                continue
            pair = pair.rename(columns={"diagnosis_std_sub1": "sub1_diagnosis_std", "diagnosis_std_other": "other_diagnosis_std", "birads_std_sub1": "sub1_birads_std", "birads_std_other": "other_birads_std"})
            for task in ["diagnosis", "birads"]:
                if task == "diagnosis":
                    sub1_vals = diagnosis_to_binary(pair["sub1_diagnosis_std"])
                    other_vals = diagnosis_to_binary(pair["other_diagnosis_std"])
                else:
                    valid = pair[["sub1_birads_std", "other_birads_std"]].copy()
                    valid = valid[valid["sub1_birads_std"].isin(BIRADS_LABELS) & valid["other_birads_std"].isin(BIRADS_LABELS)]
                    sub1_vals = valid["sub1_birads_std"]
                    other_vals = valid["other_birads_std"]
                m = _calc_consistency_metrics(sub1_vals, other_vals)
                ci = _bootstrap_consistency_ci(sub1_vals, other_vals, n_bootstrap=n_bootstrap, seed=seed)
                rows.append(
                    {
                        "doctor_id": doctor_id,
                        "group": df[df["doctor_id"] == doctor_id]["group"].dropna().iloc[0] if not df[df["doctor_id"] == doctor_id].empty else "",
                        "mode": mode,
                        "task": task,
                        **m,
                        **ci,
                    }
                )

        # significance: assisted vs independent per doctor
        sub1_ind = df[(df["doctor_id"] == "sub_1") & (df["mode"] == "independent")][["id", "diagnosis_std", "birads_std"]].copy()
        sub1_ast = df[(df["doctor_id"] == "sub_1") & (df["mode"] == "assisted")][["id", "diagnosis_std", "birads_std"]].copy()
        doc_ind = df[(df["doctor_id"] == doctor_id) & (df["mode"] == "independent")][["id", "diagnosis_std", "birads_std"]].copy()
        doc_ast = df[(df["doctor_id"] == doctor_id) & (df["mode"] == "assisted")][["id", "diagnosis_std", "birads_std"]].copy()
        pair_ind = sub1_ind.merge(doc_ind, on="id", how="inner", suffixes=("_sub1", "_other")).rename(
            columns={"diagnosis_std_sub1": "sub1_diagnosis_std", "diagnosis_std_other": "other_diagnosis_std", "birads_std_sub1": "sub1_birads_std", "birads_std_other": "other_birads_std"}
        )
        pair_ast = sub1_ast.merge(doc_ast, on="id", how="inner", suffixes=("_sub1", "_other")).rename(
            columns={"diagnosis_std_sub1": "sub1_diagnosis_std", "diagnosis_std_other": "other_diagnosis_std", "birads_std_sub1": "sub1_birads_std", "birads_std_other": "other_birads_std"}
        )
        for task in ["diagnosis", "birads"]:
            for metric in ["agreement", "kappa", "weighted_kappa"]:
                diff, p_val, n_used = _paired_perm_metric_p(pair_ind, pair_ast, task=task, metric=metric, n_permute=n_permute, seed=seed)
                sig_rows.append(
                    {
                        "doctor_id": doctor_id,
                        "group": df[df["doctor_id"] == doctor_id]["group"].dropna().iloc[0] if not df[df["doctor_id"] == doctor_id].empty else "",
                        "task": task,
                        "metric": metric,
                        "diff_assisted_minus_independent": diff,
                        "p_value": p_val,
                        "n_paired": n_used,
                    }
                )
    return pd.DataFrame(rows), pd.DataFrame(sig_rows)


def plot_consistency_forest(consistency_df: pd.DataFrame, significance_df: pd.DataFrame, out_dir: Path) -> None:
    if consistency_df.empty:
        return
    for task in ["diagnosis", "birads"]:
        tdf = consistency_df[consistency_df["task"] == task].copy()
        if tdf.empty:
            continue
        ordered = GROUP_DOCTORS["low"] + GROUP_DOCTORS["primary"]
        present = set(tdf["doctor_id"].unique().tolist())
        doctors = [d for d in ordered if d in present]
        y_labels = [CONSISTENCY_LABEL_MAP.get(d, d) for d in doctors]
        metric_cfg = [
            ("agreement", "agreement_ci_low", "agreement_ci_high", "Agreement"),
            ("kappa", "kappa_ci_low", "kappa_ci_high", "Kappa"),
            ("weighted_kappa", "weighted_kappa_ci_low", "weighted_kappa_ci_high", "Weighted Kappa"),
        ]
        fig, axes = plt.subplots(1, 3, figsize=(15, max(4.5, len(doctors) * 0.7)), sharey=True)
        for ax, (metric_key, low_key, high_key, title) in zip(axes, metric_cfg):
            sig_sdf = significance_df[
                (significance_df["task"] == task) & (significance_df["metric"] == metric_key)
            ][["doctor_id", "p_value"]].copy()
            sig_lookup = {r["doctor_id"]: r["p_value"] for _, r in sig_sdf.iterrows()}
            right_edge = 1.12
            for mode, color, y_shift in [
                ("independent", DISPLAY_MODE_COLORS["independent"], -0.12),
                ("assisted", DISPLAY_MODE_COLORS["assisted"], 0.12),
            ]:
                sdf = tdf[tdf["mode"] == mode].copy()
                y_map = {doc: i for i, doc in enumerate(doctors)}
                for _, row in sdf.iterrows():
                    y = y_map[row["doctor_id"]] + y_shift
                    x = row[metric_key]
                    if pd.isna(x):
                        continue
                    ax.scatter(x, y, color=color, edgecolor="none", s=40, zorder=3)
                    lo = row[low_key]
                    hi = row[high_key]
                    if pd.notna(lo) and pd.notna(hi):
                        ax.plot([lo, hi], [y, y], color="black", lw=1.2, zorder=2)
                    right_edge = max(right_edge, float(hi) if pd.notna(hi) else x)
            # Add significance star per doctor (assisted vs independent), without extra line.
            y_map = {doc: i for i, doc in enumerate(doctors)}
            for doc in doctors:
                y = y_map[doc]
                x_star = right_edge + 0.04
                ax.text(x_star, y, significance_stars(sig_lookup.get(doc, np.nan)), va="center", ha="left", fontsize=10)
            ax.set_title(title)
            ax.set_xlabel("Value")
            ax.set_yticks(range(len(doctors)))
            ax.set_yticklabels(y_labels)
            ax.set_xlim(-0.2, right_edge + 0.16)
            # Keep low and primary groups visually separated and non-interleaved.
            if len(GROUP_DOCTORS["low"]) > 0 and len(doctors) >= len(GROUP_DOCTORS["low"]):
                boundary = len(GROUP_DOCTORS["low"]) - 0.5
                ax.axhline(boundary, color="gray", lw=1.0, linestyle="--", alpha=0.7)
            style_axis(ax)
        handles = [
            plt.Line2D([0], [0], marker="o", linestyle="", markerfacecolor=DISPLAY_MODE_COLORS["independent"], markeredgecolor="none", label="Independent"),
            plt.Line2D([0], [0], marker="o", linestyle="", markerfacecolor=DISPLAY_MODE_COLORS["assisted"], markeredgecolor="none", label="Assisted"),
        ]
        axes[0].legend(handles=handles, loc="upper left", frameon=False)
        fig.suptitle(f"{task.capitalize()} Consistency vs senior_sub_1", y=1.02)
        fig.tight_layout(rect=[0, 0, 1, 0.95]) 
        fig.savefig(out_dir / f"consistency_vs_sub1_forest_{task}.png", dpi=600, bbox_inches="tight")
        plt.close(fig)


def format_p_value(p_value: float) -> str:
    if pd.isna(p_value):
        return "p=NA"
    if p_value < 0.001:
        return "p<0.001"
    if p_value < 0.01:
        return f"p={p_value:.3f}"
    return f"p={p_value:.2f}"


def _build_scope_tables_for_grouped(df: pd.DataFrame) -> list[tuple[str, str, pd.DataFrame]]:
    scopes: list[tuple[str, str, pd.DataFrame]] = []
    for group_key in GROUP_DOCTORS:
        gdf = df[df["group"] == group_key].copy()
        scopes.append((group_key, GROUP_NAME_EN[group_key], gdf))
    scopes.append(("overall", "Overall", df.copy()))
    return scopes


def analyze_time_by_group(df: pd.DataFrame, out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    paired_rows = []
    for scope_key, scope_name, sdf in _build_scope_tables_for_grouped(df):
        tdf = sdf[sdf["mode"].isin(MODES)][["doctor_id", "mode", "time_seconds"]].dropna().copy()
        if tdf.empty:
            paired_rows.append(
                {
                    "scope": scope_key,
                    "scope_name": scope_name,
                    "paired_t_test_p_value": np.nan,
                    "n_doctors_used": 0,
                }
            )
            continue
        summary = (
            tdf.groupby(["doctor_id", "mode"], as_index=False)
            .agg(mean_time_seconds=("time_seconds", "mean"), median_time_seconds=("time_seconds", "median"), n_cases=("time_seconds", "count"))
        )
        summary.insert(0, "scope", scope_key)
        summary.insert(1, "scope_name", scope_name)
        rows.append(summary)
        pivot = summary.pivot(index="doctor_id", columns="mode", values="mean_time_seconds").reset_index()
        if "assisted" not in pivot.columns:
            pivot["assisted"] = np.nan
        if "independent" not in pivot.columns:
            pivot["independent"] = np.nan
        paired = pivot.dropna(subset=["assisted", "independent"]).copy()
        p_value = np.nan
        if len(paired) >= 2:
            p_value = float(ttest_rel(paired["assisted"], paired["independent"], nan_policy="omit").pvalue)
        paired_rows.append(
            {
                "scope": scope_key,
                "scope_name": scope_name,
                "paired_t_test_p_value": p_value,
                "n_doctors_used": int(len(paired)),
            }
        )
    doctor_time_df = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    paired_test_df = pd.DataFrame(paired_rows)
    doctor_time_df.to_csv(out_dir / "group_time_per_doctor_summary.csv", index=False, encoding="utf-8-sig")
    paired_test_df.to_csv(out_dir / "group_time_paired_tests.csv", index=False, encoding="utf-8-sig")
    return doctor_time_df, paired_test_df


def plot_time_by_group(doctor_time_df: pd.DataFrame, paired_test_df: pd.DataFrame, out_dir: Path) -> None:
    if doctor_time_df.empty:
        return
    order_scope = ["high", "low", "primary", "overall"]
    scope_to_name = {k: v for k, v in GROUP_NAME_EN.items()}
    scope_to_name["overall"] = "Overall"
    plot_df = doctor_time_df[["scope", "scope_name", "doctor_id", "mode", "mean_time_seconds"]].dropna().copy()
    plot_df = plot_df[plot_df["mode"].isin(MODES)].copy()
    present_scopes = [scope for scope in order_scope if scope in set(plot_df["scope"].tolist())]
    if not present_scopes:
        return

    fig, ax = plt.subplots(figsize=(3.2 * len(present_scopes) + 1.2, 6.0))
    group_centers = np.arange(len(present_scopes), dtype=float) * 1.35
    mode_offsets = {"independent": -0.22, "assisted": 0.22}
    mode_colors = DISPLAY_MODE_COLORS.copy()
    rng = np.random.default_rng(42)
    ymax = 0.0

    for scope_idx, scope_key in enumerate(present_scopes):
        scope_name = scope_to_name[scope_key]
        scope_df = plot_df[plot_df["scope"] == scope_key].copy()
        center = group_centers[scope_idx]

        for mode in MODES:
            values = (
                pd.to_numeric(
                    scope_df.loc[scope_df["mode"] == mode, "mean_time_seconds"],
                    errors="coerce",
                )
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
                patch.set(facecolor=mode_colors[mode], edgecolor="black", linewidth=1.2)
            for key in ["whiskers", "caps", "medians"]:
                for artist in bp[key]:
                    artist.set(color="black", linewidth=1.1)
            jitter = rng.normal(0.0, 0.025, size=values.size)
            ax.scatter(
                np.full(values.size, pos) + jitter,
                values,
                color="dimgray",
                edgecolor="black",
                linewidth=0.4,
                s=32,
                alpha=0.9,
                zorder=3,
            )
            ymax = max(ymax, float(np.nanmax(values)))

    p_lookup = {
        row["scope"]: format_p_value(float(row["paired_t_test_p_value"])) if pd.notna(row["paired_t_test_p_value"]) else "p=NA"
        for _, row in paired_test_df.iterrows()
    }
    text_y = ymax * 1.08 if ymax > 0 else 1.0
    line_y = ymax * 1.04 if ymax > 0 else 0.8
    for scope_idx, scope_key in enumerate(present_scopes):
        center = group_centers[scope_idx]
        x_left = center + mode_offsets["independent"]
        x_right = center + mode_offsets["assisted"]
        ax.plot([x_left, x_left, x_right, x_right], [line_y * 0.985, line_y, line_y, line_y * 0.985], color="black", lw=1.0)
        ax.text(center, text_y, p_lookup.get(scope_key, "p=NA"), ha="center", va="bottom", fontsize=10)

    ax.set_xticks(group_centers)
    ax.set_xticklabels([scope_to_name[scope] for scope in present_scopes], rotation=15, ha="right")
    ax.set_xlabel("")
    ax.set_ylabel("Mean time per reader (seconds)")
    ax.set_title("Reading Time by Group and Mode")
    ax.set_ylim(0, max(1.0, text_y * 1.08))
    style_axis(ax)
    legend_handles = [
        plt.Line2D([0], [0], color="black", lw=0, marker="s", markersize=10, markerfacecolor=mode_colors["independent"], label="Independent"),
        plt.Line2D([0], [0], color="black", lw=0, marker="s", markersize=10, markerfacecolor=mode_colors["assisted"], label="Assisted"),
    ]
    ax.legend(handles=legend_handles, loc="upper right", frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "group_time_distribution_boxplot.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def analyze_subjective_scores_by_group(df: pd.DataFrame, out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    question_text = {
        "q1": "Q1",
        "q2": "Q2",
        "q3": "Q3",
        "q4": "Q4",
        "q5": "Q5",
    }
    long_rows = []
    for scope_key, scope_name, sdf in _build_scope_tables_for_grouped(df):
        adf = sdf[sdf["mode"] == "assisted"].copy()
        for q in ["q1", "q2", "q3", "q4", "q5"]:
            qdf = adf[[q]].dropna()
            total = int(len(qdf))
            for score in [1, 2, 3, 4, 5]:
                count = int((qdf[q] == score).sum())
                pct = float(100.0 * count / total) if total > 0 else 0.0
                long_rows.append(
                    {
                        "scope": scope_key,
                        "scope_name": scope_name,
                        "question_key": q,
                        "question_text": question_text[q],
                        "score": score,
                        "count": count,
                        "percentage": pct,
                        "n_answers": total,
                    }
                )
    long_df = pd.DataFrame(long_rows)
    wide_df = (
        long_df.pivot_table(
            index=["scope", "scope_name", "question_key", "question_text"],
            columns="score",
            values="percentage",
            fill_value=0.0,
        )
        .reset_index()
        .rename_axis(None, axis=1)
    )
    long_df.to_csv(out_dir / "group_subjective_score_distribution_long.csv", index=False, encoding="utf-8-sig")
    wide_df.to_csv(out_dir / "group_subjective_score_distribution_wide.csv", index=False, encoding="utf-8-sig")
    return long_df, wide_df


def plot_subjective_scores_by_group(long_df: pd.DataFrame, out_dir: Path) -> None:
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
        scope_name = str(sdf["scope_name"].iloc[0])
        pivot_df = (
            sdf.pivot_table(index=["question_key", "question_text"], columns="score", values="percentage", fill_value=0.0)
            .reset_index()
        )
        ordered_keys = ["q1", "q2", "q3", "q4", "q5"]
        key_indexed = pivot_df.set_index("question_key")
        key_indexed = key_indexed.reindex([k for k in ordered_keys if k in key_indexed.index]).reset_index()
        if key_indexed.empty:
            continue
        fig, ax = plt.subplots(figsize=(12, 5.5))
        left = np.zeros(len(key_indexed))
        for score in [5, 4, 3, 2, 1]:
            values = key_indexed[score].to_numpy(dtype=float) if score in key_indexed.columns else np.zeros(len(key_indexed))
            ax.barh(
                np.arange(len(key_indexed)),
                values,
                left=left,
                color=color_map[score],
                edgecolor="white",
                label=legend_map[score],
            )
            left += values
        ax.set_yticks(np.arange(len(key_indexed)))
        ax.set_yticklabels(key_indexed["question_text"].tolist())
        ax.set_xlim(0, 100)
        ax.set_xlabel("Percentage (%)")
        ax.set_title(f"{scope_name} Subjective Report Scores (Assisted)")
        ax.invert_yaxis()
        style_axis(ax)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=5, frameon=False)
        fig.tight_layout()
        fig.savefig(out_dir / f"{scope_key}_subjective_score_stacked.png", dpi=600, bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    args = parse_args()
    setup_plot_style()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "groups").mkdir(parents=True, exist_ok=True)
    consistency_dir = args.output_dir / "consistency"
    consistency_dir.mkdir(parents=True, exist_ok=True)

    analysis_df = load_analysis_table(args.subs_dir, args.questionnaire)
    analysis_df.to_csv(args.output_dir / "analysis_long_table.csv", index=False, encoding="utf-8-sig")

    mapping_rows = []
    for group_key, doctors in GROUP_DOCTORS.items():
        for d in doctors:
            mapping_rows.append({"group": group_key, "group_zh": GROUP_NAME_ZH[group_key], "doctor_id": d})
    pd.DataFrame(mapping_rows).to_csv(args.output_dir / "group_doctor_mapping.csv", index=False, encoding="utf-8-sig")

    # Group-level outputs and metrics
    doctor_metric_df, group_metric_ci_df = group_doctor_level_metrics(
        analysis_df, n_bootstrap=args.bootstrap_n, seed=args.seed
    )
    doctor_metric_df.to_csv(args.output_dir / "doctor_level_metrics.csv", index=False, encoding="utf-8-sig")
    group_metric_ci_df.to_csv(args.output_dir / "group_metrics_with_ci.csv", index=False, encoding="utf-8-sig")
    group_roc_df = plot_group_outputs(
        analysis_df, out_dir=args.output_dir, n_bootstrap=args.bootstrap_n, seed=args.seed
    )
    group_roc_df.to_csv(args.output_dir / "group_roc_stats.csv", index=False, encoding="utf-8-sig")
    truth_base_df = build_truth_table(args.questionnaire)
    model_curve = load_model_birads_curve(
        args.model_birads_csv,
        truth_df=truth_base_df,
        n_bootstrap=args.bootstrap_n,
        seed=args.seed,
    )
    mode_model_roc_df = plot_birads_mode_compare_with_model(
        analysis_df,
        out_dir=args.output_dir,
        model_curve=model_curve,
        n_bootstrap=args.bootstrap_n,
        seed=args.seed,
    )
    mode_model_roc_df.to_csv(args.output_dir / "birads_roc_compare_modes_with_model_stats.csv", index=False, encoding="utf-8-sig")
    group_auc_tests_df = run_group_auc_tests(analysis_df, n_permute=args.permute_n, seed=args.seed)
    group_auc_tests_df.to_csv(args.output_dir / "group_auc_tests.csv", index=False, encoding="utf-8-sig")
    categorical_tests_df = run_supplementary_categorical_tests(analysis_df)
    categorical_tests_df.to_csv(args.output_dir / "group_categorical_tests.csv", index=False, encoding="utf-8-sig")

    # 4A/4B comparison
    count_df = analyze_4a_4b(
        analysis_df,
        out_dir=args.output_dir,
        n_bootstrap=args.bootstrap_n,
        n_permute=args.permute_n,
        seed=args.seed,
    )
    count_df.to_csv(args.output_dir / "group_4A_4B_counts_per_doctor_ci.csv", index=False, encoding="utf-8-sig")

    # Time cost and subjective scoring (group + overall)
    group_time_df, group_time_test_df = analyze_time_by_group(analysis_df, out_dir=args.output_dir)
    plot_time_by_group(group_time_df, paired_test_df=group_time_test_df, out_dir=args.output_dir)
    subjective_long_df, _ = analyze_subjective_scores_by_group(analysis_df, out_dir=args.output_dir)
    plot_subjective_scores_by_group(subjective_long_df, out_dir=args.output_dir)

    # Consistency vs sub_1 (low + primary only)
    consistency_df, consistency_sig_df = analyze_consistency_vs_sub1(
        analysis_df,
        out_dir=consistency_dir,
        n_bootstrap=args.bootstrap_n,
        n_permute=args.permute_n,
        seed=args.seed,
    )
    consistency_df.to_csv(consistency_dir / "consistency_vs_sub1_per_doctor.csv", index=False, encoding="utf-8-sig")
    consistency_sig_df.to_csv(consistency_dir / "consistency_vs_sub1_significance.csv", index=False, encoding="utf-8-sig")
    plot_consistency_forest(consistency_df, consistency_sig_df, out_dir=consistency_dir)

    print(f"输出目录: {args.output_dir.resolve()}")
    print(f"主长表: {(args.output_dir / 'analysis_long_table.csv').resolve()}")
    print(f"组指标(CI): {(args.output_dir / 'group_metrics_with_ci.csv').resolve()}")
    print(f"AUC检验: {(args.output_dir / 'group_auc_tests.csv').resolve()}")
    print(f"分类补充检验: {(args.output_dir / 'group_categorical_tests.csv').resolve()}")
    print(f"4A/4B统计: {(args.output_dir / 'group_4A_4B_counts_per_doctor_ci.csv').resolve()}")
    print(f"时间统计: {(args.output_dir / 'group_time_per_doctor_summary.csv').resolve()}")
    print(f"时间配对检验: {(args.output_dir / 'group_time_paired_tests.csv').resolve()}")
    print(f"主观评分分布: {(args.output_dir / 'group_subjective_score_distribution_long.csv').resolve()}")
    print(f"一致性指标: {(consistency_dir / 'consistency_vs_sub1_per_doctor.csv').resolve()}")
    print(f"一致性显著性: {(consistency_dir / 'consistency_vs_sub1_significance.csv').resolve()}")


if __name__ == "__main__":
    main()
