"""Analyze softmax logit saturation, calibration error, and threshold shift
between Devign (human-written) and LLMVul (LLM-attributed) evaluations.

Uses the selected fine-tuned CodeBERT checkpoint (results/models/codebert_paper_selected)
with zero retraining to quantify:
1. Predicted probability & raw logit distributions across Devign Val, E1 Test, and E2 LLMVul.
2. Calibration metrics: Brier score and Expected Calibration Error (ECE, 10 bins).
3. Probability threshold sweep (0.50 -> 0.9999) and logit-margin threshold sweep.
4. Publication-ready 2-panel figure: results/figures/calibration_logit_saturation.png
"""

import json
import logging
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("calibration_shift")


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error across equal-width probability bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        count = int(np.sum(mask))
        if count > 0:
            avg_conf = float(np.mean(y_prob[mask]))
            avg_acc = float(np.mean(y_true[mask]))
            ece += (count / n) * abs(avg_acc - avg_conf)
    return float(ece)


def extract_logits_and_probs(
    model: torch.nn.Module,
    tokenizer: Any,
    texts: List[str],
    device: torch.device,
    batch_size: int = 32,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return raw binary logit margins (logit_1 - logit_0) and P(vuln) probabilities."""
    margins: List[float] = []
    probs: List[float] = []
    model.eval()
    for i in range(0, len(texts), batch_size):
        enc = tokenizer(
            texts[i : i + batch_size],
            truncation=True,
            max_length=512,
            padding=True,
            return_tensors="pt",
        ).to(device)
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            logits = model(**enc).logits.float()
            p = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
            m = (logits[:, 1] - logits[:, 0]).cpu().numpy()
        probs.extend(p.tolist())
        margins.extend(m.tolist())
    return np.array(margins, dtype=np.float64), np.array(probs, dtype=np.float64)


def summarize_cohort(name: str, y: np.ndarray, margins: np.ndarray, probs: np.ndarray) -> Dict[str, Any]:
    brier = float(brier_score_loss(y, probs))
    ece = compute_ece(y, probs, n_bins=10)
    auc = float(roc_auc_score(y, probs))
    safe_mask = y == 0
    vuln_mask = y == 1
    return {
        "cohort": name,
        "count": int(len(y)),
        "positive_rate": round(float(np.mean(y)), 4),
        "roc_auc": round(auc, 4),
        "brier_score": round(brier, 4),
        "ece_10bin": round(ece, 4),
        "prob_mean": round(float(np.mean(probs)), 4),
        "prob_median": round(float(np.median(probs)), 4),
        "prob_p10": round(float(np.percentile(probs, 10)), 4),
        "prob_p90": round(float(np.percentile(probs, 90)), 4),
        "prob_safe_mean": round(float(np.mean(probs[safe_mask])), 4),
        "prob_vuln_mean": round(float(np.mean(probs[vuln_mask])), 4),
        "logit_margin_mean": round(float(np.mean(margins)), 4),
        "logit_margin_std": round(float(np.std(margins)), 4),
        "logit_margin_median": round(float(np.median(margins)), 4),
        "logit_margin_safe_mean": round(float(np.mean(margins[safe_mask])), 4),
        "logit_margin_vuln_mean": round(float(np.mean(margins[vuln_mask])), 4),
    }


def eval_threshold(y: np.ndarray, scores: np.ndarray, threshold: float) -> Dict[str, Any]:
    pred = (scores >= threshold).astype(int)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        "threshold": float(threshold),
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "precision": round(float(precision_score(y, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y, pred, zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y, pred, average="macro", zero_division=0)), 4),
        "fnr": round(float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0, 4),
        "fpr": round(float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0, 4),
        "predicted_positive": int(tp + fp),
    }


def plot_saturation_and_roc(
    p_e1: np.ndarray,
    y_e1: np.ndarray,
    p_e2: np.ndarray,
    y_e2: np.ndarray,
    m_e2: np.ndarray,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))

    # Left panel: Predicted probability distribution density (E1 vs E2)
    bins = np.linspace(0.0, 1.0, 26)
    axes[0].hist(p_e1, bins=bins, density=True, alpha=0.55, label="E1: Devign Test (Human)", color="#1f77b4", edgecolor="white")
    axes[0].hist(p_e2, bins=bins, density=True, alpha=0.55, label="E2: LLMVul Holdout (LLM)", color="#d62728", edgecolor="white")
    axes[0].axvline(0.5, color="black", linestyle="--", linewidth=1.2, label="Default Cutoff (0.50)")
    axes[0].set_title("(a) Predicted Vulnerability Probability Shift")
    axes[0].set_xlabel("Predicted Probability P(Vulnerable)")
    axes[0].set_ylabel("Density")
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend(loc="upper left", fontsize=8.5)

    # Right panel: ROC curves showing intact ranking power despite saturation
    fpr1, tpr1, _ = roc_curve(y_e1, p_e1)
    fpr2, tpr2, _ = roc_curve(y_e2, m_e2)
    auc1 = roc_auc_score(y_e1, p_e1)
    auc2 = roc_auc_score(y_e2, m_e2)

    axes[1].plot(fpr1, tpr1, linewidth=2.2, color="#1f77b4", label=f"E1 Devign Test (AUC = {auc1:.4f})")
    axes[1].plot(fpr2, tpr2, linewidth=2.2, color="#d62728", label=f"E2 LLMVul Holdout (AUC = {auc2:.4f})")
    axes[1].plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1.2, label="Random Chance (AUC = 0.50)")
    axes[1].set_title("(b) Threshold-Independent Ranking (ROC Curves)")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate (Recall)")
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend(loc="lower right", fontsize=8.5)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    logger.info(f"Saved calibration & ROC saturation figure to {out_path}")


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = ROOT / "results/models/codebert_paper_selected"
    logger.info(f"Loading selected CodeBERT checkpoint from {ckpt_dir} on {device}...")

    tokenizer = AutoTokenizer.from_pretrained(str(ckpt_dir), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(str(ckpt_dir), local_files_only=True).to(device)

    val_df = pd.read_parquet(ROOT / "datasets/raw/full/devign/validation.parquet")
    test_df = pd.read_parquet(ROOT / "datasets/raw/full/devign/test.parquet")
    with open(ROOT / "datasets/processed/llmvul_test_clean.jsonl", "r", encoding="utf-8") as f:
        ll_items = [json.loads(line) for line in f if line.strip()]

    logger.info("Extracting logits & probabilities for Devign Val, Devign Test (E1), and LLMVul Holdout (E2)...")
    m_val, p_val = extract_logits_and_probs(model, tokenizer, val_df["func"].tolist(), device)
    y_val = val_df["target"].astype(int).to_numpy()

    m_e1, p_e1 = extract_logits_and_probs(model, tokenizer, test_df["func"].tolist(), device)
    y_e1 = test_df["target"].astype(int).to_numpy()

    m_e2, p_e2 = extract_logits_and_probs(model, tokenizer, [x["code"] for x in ll_items], device)
    y_e2 = np.array([int(x["target"]) for x in ll_items])

    cohorts = {
        "devign_val": summarize_cohort("Devign Validation", y_val, m_val, p_val),
        "e1_devign_test": summarize_cohort("E1 Devign Test", y_e1, m_e1, p_e1),
        "e2_llmvul_holdout": summarize_cohort("E2 LLMVul Holdout", y_e2, m_e2, p_e2),
    }

    prob_thresholds = [0.50, 0.70, 0.80, 0.85, 0.90, 0.95, 0.99, 0.999, 0.9995]
    prob_sweep_e2 = [eval_threshold(y_e2, p_e2, th) for th in prob_thresholds]

    # Logit-margin sweep on E2 using raw logits (avoids float16/softmax saturation clipping)
    best_logit_row = None
    logit_sweep_e2 = []
    # Sweep candidate logit cutoffs across quantiles of E2 raw logit margins
    for q in [50, 70, 80, 85, 90, 92, 95]:
        th_m = float(np.percentile(m_e2, q))
        row = eval_threshold(y_e2, m_e2, th_m)
        row["e2_quantile"] = q
        logit_sweep_e2.append(row)
        if best_logit_row is None or row["macro_f1"] > best_logit_row["macro_f1"]:
            best_logit_row = row

    fig_path = ROOT / "results/figures/calibration_logit_saturation.png"
    plot_saturation_and_roc(p_e1, y_e1, p_e2, y_e2, m_e2, fig_path)

    report = {
        "checkpoint": str(ckpt_dir.relative_to(ROOT)),
        "cohorts": cohorts,
        "e2_probability_threshold_sweep": prob_sweep_e2,
        "e2_logit_quantile_sweep": logit_sweep_e2,
        "e2_best_logit_quantile_oracle": best_logit_row,
        "figure": str(fig_path.relative_to(ROOT)),
    }

    out_json = ROOT / "results/metrics/calibration_shift_analysis.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info(f"Saved complete calibration shift analysis to {out_json}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
