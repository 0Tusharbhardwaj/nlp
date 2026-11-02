"""Domain Adaptation Training and Evaluation Engine for CodeBERT.

Implements:
- Experiment E4: AI-Native Training (Trained on LLMVul, evaluated on LLMVul holdout)
- Experiment E3: Joint Training (Trained on Devign + LLMVul, evaluated on both LLMVul and Devign holdouts)
- Weighted Cross-Entropy Loss to handle class imbalance
- PyTorch AMP (FP16) mixed precision for NVIDIA RTX 3050 (6GB VRAM)
- Gradient Accumulation for effective batch size 32
- Comprehensive metric logging (Accuracy, Precision, Recall, Macro F1, FPR, FNR, ROC-AUC)
"""

import argparse
import json
import logging
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

# Project imports
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.evaluation.metrics import compute_vulnerability_metrics
from src.utils.config import set_seed

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger("domain_adaptation")


class CodeDataset(Dataset):
    """Memory-efficient PyTorch Dataset for tokenized code."""

    def __init__(self, encodings: Dict[str, Any], labels: List[int]):
        self.input_ids = torch.tensor(encodings["input_ids"], dtype=torch.long)
        self.attention_mask = torch.tensor(encodings["attention_mask"], dtype=torch.long)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels": self.labels[idx],
        }

    def __len__(self) -> int:
        return len(self.labels)


def load_jsonl(path: Path) -> Tuple[List[str], List[int]]:
    codes: List[str] = []
    labels: List[int] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            code = item.get("code", item.get("func", ""))
            label = int(item.get("target", item.get("label", 0)))
            codes.append(code)
            labels.append(label)
    return codes, labels


def compute_class_weights(labels: List[int], device: torch.device) -> torch.Tensor:
    total = len(labels)
    n_0 = sum(1 for y in labels if y == 0)
    n_1 = sum(1 for y in labels if y == 1)
    w0 = total / (2.0 * max(n_0, 1))
    w1 = total / (2.0 * max(n_1, 1))
    weights = torch.tensor([w0, w1], dtype=torch.float, device=device)
    logger.info(f"Class Weights -> Class 0 (Safe): {w0:.3f} | Class 1 (Vulnerable): {w1:.3f}")
    return weights


def evaluate_dataset(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> Dict[str, Any]:
    model.eval()
    all_preds: List[int] = []
    all_targets: List[int] = []
    all_scores: List[float] = []

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            with torch.amp.autocast("cuda"):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                logits = outputs.logits
                probs = torch.softmax(logits, dim=-1)

            preds = torch.argmax(logits, dim=-1).cpu().numpy().tolist()
            scores = probs[:, 1].cpu().numpy().tolist()
            targets = labels.cpu().numpy().tolist()

            all_preds.extend(preds)
            all_scores.extend(scores)
            all_targets.extend(targets)

    metrics = compute_vulnerability_metrics(all_targets, all_preds, all_scores)
    return metrics


def train_experiment(
    exp_name: str,
    train_path: Path,
    val_path: Path,
    test_paths: Dict[str, Path],
    output_dir: Path,
    epochs: int = 3,
    micro_batch_size: int = 4,
    grad_accum_steps: int = 8,
    lr: float = 2e-5,
    max_len: int = 384,
    seed: int = 42,
    max_train_samples: Optional[int] = None,
) -> Dict[str, Any]:
    set_seed(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    logger.info("=" * 70)
    logger.info(f"STARTING EXPERIMENT: {exp_name.upper()}")
    logger.info(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    logger.info(f"Hyperparameters: Epochs={epochs}, MicroBatch={micro_batch_size}, GradAccum={grad_accum_steps} (EffBatch={micro_batch_size * grad_accum_steps}), LR={lr}, MaxLen={max_len}")
    logger.info("=" * 70)

    tokenizer = AutoTokenizer.from_pretrained("microsoft/codebert-base", use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained("microsoft/codebert-base", num_labels=2)
    model.to(device)

    # Load raw data
    logger.info(f"Loading training data from {train_path}...")
    train_codes, train_labels = load_jsonl(train_path)
    if max_train_samples and max_train_samples < len(train_codes):
        train_codes = train_codes[:max_train_samples]
        train_labels = train_labels[:max_train_samples]

    logger.info(f"Loading validation data from {val_path}...")
    val_codes, val_labels = load_jsonl(val_path)
    if max_train_samples and max_train_samples < len(val_codes):
        val_codes = val_codes[:max_train_samples // 4]
        val_labels = val_labels[:max_train_samples // 4]

    logger.info(f"Train samples: {len(train_codes)} ({sum(train_labels)} vuln) | Val samples: {len(val_codes)} ({sum(val_labels)} vuln)")

    # Tokenization
    logger.info("Tokenizing training set...")
    train_enc = tokenizer(train_codes, padding="max_length", truncation=True, max_length=max_len)
    logger.info("Tokenizing validation set...")
    val_enc = tokenizer(val_codes, padding="max_length", truncation=True, max_length=max_len)

    train_dataset = CodeDataset(train_enc, train_labels)
    val_dataset = CodeDataset(val_enc, val_labels)

    train_loader = DataLoader(train_dataset, batch_size=micro_batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=micro_batch_size * 2, shuffle=False)

    # Optimization & Loss
    class_weights = compute_class_weights(train_labels, device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    no_decay = ["bias", "LayerNorm.weight"]
    optimizer_grouped_parameters = [
        {
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": 0.01,
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(optimizer_grouped_parameters, lr=lr)

    total_training_steps = (len(train_loader) // grad_accum_steps) * epochs
    warmup_steps = int(total_training_steps * 0.10)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_training_steps,
    )
    scaler = torch.amp.GradScaler("cuda")

    best_val_macro_f1 = -1.0
    best_checkpoint_path = output_dir / "best_model.pt"
    history = []

    start_time = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        optimizer.zero_grad()
        epoch_start = time.time()

        for step, batch in enumerate(train_loader, 1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            with torch.amp.autocast("cuda"):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                loss = criterion(outputs.logits, labels)
                loss = loss / grad_accum_steps

            scaler.scale(loss).backward()
            total_loss += loss.item() * grad_accum_steps

            if step % grad_accum_steps == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()

            if step % (grad_accum_steps * 50) == 0:
                elapsed = time.time() - epoch_start
                rate = step / elapsed
                logger.info(f"Epoch {epoch}/{epochs} | Step {step}/{len(train_loader)} ({rate:.1f} steps/s) | Running Loss: {total_loss / step:.4f}")

        avg_train_loss = total_loss / len(train_loader)

        # Validation evaluation
        val_metrics = evaluate_dataset(model, val_loader, device)
        val_macro_f1 = val_metrics["macro_f1"]
        val_acc = val_metrics["accuracy"]
        logger.info(
            f"--> Epoch {epoch}/{epochs} Summary | Train Loss: {avg_train_loss:.4f} | "
            f"Val Acc: {val_acc:.4f} | Val Macro F1: {val_macro_f1:.4f} | "
            f"Val Recall: {val_metrics['recall']:.4f} | Val FPR: {val_metrics['false_positive_rate']:.4f}"
        )

        history.append({
            "epoch": epoch,
            "train_loss": avg_train_loss,
            "val_metrics": val_metrics,
        })

        if val_macro_f1 > best_val_macro_f1:
            best_val_macro_f1 = val_macro_f1
            logger.info(f"[+] NEW BEST MODEL (Val Macro F1: {best_val_macro_f1:.4f}) -> Saving checkpoint to {best_checkpoint_path}")
            torch.save(model.state_dict(), best_checkpoint_path)

    total_time = time.time() - start_time
    logger.info(f"Training completed in {total_time / 60:.2f} minutes.")

    # Load best checkpoint for test evaluations
    if best_checkpoint_path.exists():
        logger.info(f"Loading best checkpoint from {best_checkpoint_path} for final evaluation...")
        model.load_state_dict(torch.load(best_checkpoint_path, map_location=device, weights_only=True))

    test_results = {}
    for test_key, test_file in test_paths.items():
        logger.info(f"Evaluating on test cohort: {test_key.upper()} ({test_file})...")
        t_codes, t_labels = load_jsonl(test_file)
        if max_train_samples and max_train_samples < len(t_codes):
            t_codes = t_codes[:max_train_samples // 4]
            t_labels = t_labels[:max_train_samples // 4]

        t_enc = tokenizer(t_codes, padding="max_length", truncation=True, max_length=max_len)
        t_dataset = CodeDataset(t_enc, t_labels)
        t_loader = DataLoader(t_dataset, batch_size=micro_batch_size * 2, shuffle=False)

        metrics = evaluate_dataset(model, t_loader, device)
        test_results[test_key] = metrics
        logger.info(f"=== TEST RESULT: {test_key.upper()} ===")
        logger.info(
            f"Acc: {metrics['accuracy']:.4f} | Macro F1: {metrics['macro_f1']:.4f} | "
            f"Precision: {metrics['precision']:.4f} | Recall: {metrics['recall']:.4f} | "
            f"FPR: {metrics['false_positive_rate']:.4f} | FNR: {metrics['false_negative_rate']:.4f} | "
            f"ROC-AUC: {metrics['roc_auc']}"
        )
        logger.info(f"Confusion Matrix: {metrics['confusion_matrix']}")

    final_report = {
        "experiment": exp_name,
        "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "training_time_minutes": round(total_time / 60, 2),
        "best_val_macro_f1": best_val_macro_f1,
        "history": history,
        "test_results": test_results,
    }

    report_path = output_dir / f"{exp_name}_evaluation_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(final_report, f, indent=2)
    logger.info(f"Full experiment report saved to {report_path}")

    # Also save to results/metrics for research paper and dashboard aggregation
    metrics_dir = ROOT / "results" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    summary_path = metrics_dir / f"{exp_name}_metrics.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(final_report, f, indent=2)
    logger.info(f"Metrics summary saved to {summary_path}")

    # Also save Hugging Face format weights for inference/API
    model.save_pretrained(output_dir / "hf_model")
    tokenizer.save_pretrained(output_dir / "hf_model")
    logger.info(f"Hugging Face format model exported to {output_dir / 'hf_model'}")

    return final_report


def main():
    parser = argparse.ArgumentParser(description="Train CodeBERT Domain Adaptation Experiments.")
    parser.add_argument("--experiment", type=str, required=True, choices=["e4", "e3", "all"], help="Experiment: 'e4' (AI-native), 'e3' (Joint), or 'all'")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs.")
    parser.add_argument("--micro_batch", type=int, default=4, help="Micro batch size per step.")
    parser.add_argument("--grad_accum", type=int, default=8, help="Gradient accumulation steps.")
    parser.add_argument("--lr", type=float, default=2e-5, help="Learning rate.")
    parser.add_argument("--max_len", type=int, default=384, help="Max sequence length.")
    parser.add_argument("--dry_run", action="store_true", help="Run quick dry-run with 100 samples.")
    args = parser.parse_args()

    data_dir = ROOT / "datasets" / "processed" / "domain_adaptation"
    results_base = ROOT / "results" / "models"
    max_samples = 100 if args.dry_run else None

    if args.experiment in ("e4", "all"):
        logger.info("Executing Experiment E4: AI-Native Training...")
        train_experiment(
            exp_name="e4_ai_native",
            train_path=data_dir / "llmvul_train.jsonl",
            val_path=data_dir / "llmvul_val.jsonl",
            test_paths={"llmvul_holdout": data_dir / "llmvul_test.jsonl"},
            output_dir=results_base / "codebert_e4_ai_native",
            epochs=args.epochs,
            micro_batch_size=args.micro_batch,
            grad_accum_steps=args.grad_accum,
            lr=args.lr,
            max_len=args.max_len,
            max_train_samples=max_samples,
        )

    if args.experiment in ("e3", "all"):
        logger.info("Executing Experiment E3: Joint Human + AI Training...")
        train_experiment(
            exp_name="e3_joint",
            train_path=data_dir / "joint_train.jsonl",
            val_path=data_dir / "joint_val.jsonl",
            test_paths={
                "llmvul_holdout": data_dir / "llmvul_test.jsonl",
                "devign_holdout": data_dir / "devign_test.jsonl",
            },
            output_dir=results_base / "codebert_e3_joint",
            epochs=args.epochs,
            micro_batch_size=args.micro_batch,
            grad_accum_steps=args.grad_accum,
            lr=args.lr,
            max_len=args.max_len,
            max_train_samples=max_samples,
        )


if __name__ == "__main__":
    main()
