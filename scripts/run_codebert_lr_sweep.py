"""Full-Scale CodeBERT Hyperparameter Sweep & Cross-Dataset Evaluation (Anaconda GPU).

Runs the exact experimental protocol specified in the research paper:
- Dataset: CodeXGLUE / Devign official splits (21,854 train / 2,732 val / 2,732 test)
- Zero-shot Cross-Dataset Holdout: LLMVul clean holdout (4,120 samples, 8 disjoint repos)
- Model: microsoft/codebert-base (125M params, unweighted Cross-Entropy)
- Tokenization: BPE truncation at 512 tokens; training padded to 512, eval dynamic batch padding
- Learning Rates Swept: [2e-5, 3e-5, 5e-5], <= 5 epochs, 10% linear warmup + linear decay, FP16, seed=42
- Batch: micro_batch=8 x grad_accum=4 (effective batch size = 32, fits safely in 6GB RTX 3050 VRAM)
- Model Selection: Best epoch per LR and overall best LR selected strictly by validation Macro F1
- Outputs:
    - results/metrics/codebert_sweep_results.json (resumable per-LR results & full epoch curves)
    - results/models/codebert_paper_selected/ (winning Hugging Face checkpoint)
    - results/figures/codebert_lr_curves.png (training loss & validation Macro F1 curves)
    - results/figures/e1_e2_confusion_matrices.png (normalized & raw confusion matrices)
"""

import argparse
import gc
import json
import logging
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger("codebert_lr_sweep")


def set_all_seeds(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class FixedTrainDataset(Dataset):
    """Training dataset padded to 512 tokens (matching Section III-D)."""

    def __init__(self, input_ids: List[List[int]], attention_mask: List[List[int]], labels: List[int]):
        self.input_ids = torch.tensor(input_ids, dtype=torch.long)
        self.attention_mask = torch.tensor(attention_mask, dtype=torch.long)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels": self.labels[idx],
        }


class DynamicEvalDataset(Dataset):
    """Evaluation dataset returning variable-length sequences for batch-longest padding."""

    def __init__(self, input_ids: List[List[int]], attention_mask: List[List[int]], labels: List[int]):
        self.input_ids = input_ids
        self.attention_mask = attention_mask
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels": self.labels[idx],
        }


def make_eval_collate(pad_token_id: int):
    def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        max_len = max(len(x["input_ids"]) for x in batch)
        input_ids, attention_mask, labels = [], [], []
        for x in batch:
            pad_n = max_len - len(x["input_ids"])
            input_ids.append(x["input_ids"] + [pad_token_id] * pad_n)
            attention_mask.append(x["attention_mask"] + [0] * pad_n)
            labels.append(x["labels"])
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    return collate_fn


def compute_metrics(y_true: List[int], y_pred: List[int], y_prob: List[float]) -> Dict[str, Any]:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    binary_f1 = f1_score(y_true, y_pred, average="binary", zero_division=0)
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    auc = roc_auc_score(y_true, y_prob) if len(set(y_true)) > 1 else 0.5
    return {
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "macro_f1": float(macro_f1),
        "binary_f1": float(binary_f1),
        "fnr": float(fnr),
        "fpr": float(fpr),
        "roc_auc": float(auc),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "predicted_vulnerable": int(tp + fp),
    }


def evaluate_model(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> Dict[str, Any]:
    model.eval()
    preds, probs, targets = [], [], []
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].numpy().tolist()
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                p = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy().tolist()
                pr = torch.argmax(logits, dim=-1).cpu().numpy().tolist()
            probs.extend(p)
            preds.extend(pr)
            targets.extend(labels)
    return compute_metrics(targets, preds, probs)


def plot_lr_curves(runs: Dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    palette = {"2e-05": "#1f77b4", "3e-05": "#ff7f0e", "5e-05": "#2ca02c"}
    labels_map = {"2e-05": "lr = 2e-5", "3e-05": "lr = 3e-5", "5e-05": "lr = 5e-5"}

    for lr_key, run in runs.items():
        epochs = [h["epoch"] for h in run["history"]]
        train_losses = [h["train_loss"] for h in run["history"]]
        val_f1s = [h["val_metrics"]["macro_f1"] for h in run["history"]]
        color = palette.get(lr_key, None)
        lbl = labels_map.get(lr_key, lr_key)
        axes[0].plot(epochs, train_losses, marker="o", linewidth=2, label=lbl, color=color)
        axes[1].plot(epochs, val_f1s, marker="s", linewidth=2, label=lbl, color=color)

    axes[0].set_title("Training Loss per Epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend()

    axes[1].set_title("Validation Macro F1 per Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Macro F1")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend()

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    logger.info(f"Saved training/validation curve figure to {out_path}")


def plot_e1_e2_cm(e1_cm: Dict[str, int], e2_cm: Dict[str, int], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(5.2, 8.2))
    for ax, cm_d, title in [
        (axes[0], e1_cm, f"(a) E1: Devign test, n = {sum(e1_cm.values()):,}"),
        (axes[1], e2_cm, f"(b) E2: LLMVul holdout, n = {sum(e2_cm.values()):,}"),
    ]:
        mat = np.array([[cm_d["tn"], cm_d["fp"]], [cm_d["fn"], cm_d["tp"]]])
        row_sums = mat.sum(axis=1, keepdims=True)
        pct = mat / np.maximum(row_sums, 1) * 100.0
        annot = np.array([
            [f"{mat[r, c]:,}\n({pct[r, c]:.1f}%)" for c in range(2)]
            for r in range(2)
        ])
        sns.heatmap(
            pct,
            annot=annot,
            fmt="",
            cmap="Blues",
            cbar=False,
            vmin=0,
            vmax=100,
            xticklabels=["Safe", "Vulnerable"],
            yticklabels=["Safe", "Vulnerable"],
            ax=ax,
            annot_kws={"size": 11},
        )
        ax.set_title(title, fontsize=11.5, pad=8)
        ax.set_ylabel("Actual")
        ax.set_xlabel("Predicted")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    logger.info(f"Saved E1/E2 confusion matrices figure to {out_path}")


def main():
    parser = argparse.ArgumentParser(description="CodeBERT LR hyperparameter sweep + E1/E2 eval.")
    parser.add_argument("--lrs", type=float, nargs="+", default=[2e-5, 3e-5, 5e-5])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--micro_batch", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--eval_batch", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("=" * 72)
    logger.info("CodeBERT Full-Scale Hyperparameter Search (Devign -> E1 & E2)")
    logger.info(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    logger.info(
        f"LRs={args.lrs} | Epochs={args.epochs} | MicroBatch={args.micro_batch} | "
        f"GradAccum={args.grad_accum} (EffBatch={args.micro_batch * args.grad_accum}) | Seed={args.seed}"
    )
    logger.info("=" * 72)

    dev_train = pd.read_parquet(ROOT / "datasets/raw/full/devign/train.parquet")
    dev_val = pd.read_parquet(ROOT / "datasets/raw/full/devign/validation.parquet")
    dev_test = pd.read_parquet(ROOT / "datasets/raw/full/devign/test.parquet")
    with open(ROOT / "datasets/processed/llmvul_test_clean.jsonl", "r", encoding="utf-8") as f:
        llmvul_items = [json.loads(line) for line in f if line.strip()]

    X_train = dev_train["func"].tolist()
    y_train = [int(x) for x in dev_train["target"].tolist()]
    X_val = dev_val["func"].tolist()
    y_val = [int(x) for x in dev_val["target"].tolist()]
    X_test = dev_test["func"].tolist()
    y_test = [int(x) for x in dev_test["target"].tolist()]
    X_llmvul = [x["code"] for x in llmvul_items]
    y_llmvul = [int(x["target"]) for x in llmvul_items]

    if args.dry_run:
        X_train, y_train = X_train[:64], y_train[:64]
        X_val, y_val = X_val[:32], y_val[:32]
        X_test, y_test = X_test[:32], y_test[:32]
        X_llmvul, y_llmvul = X_llmvul[:32], y_llmvul[:32]

    tokenizer = AutoTokenizer.from_pretrained("microsoft/codebert-base", use_fast=True, local_files_only=True)
    collate_eval = make_eval_collate(tokenizer.pad_token_id)

    logger.info("Tokenizing Devign train (padding=max_length, max_length=512)...")
    tr_enc = tokenizer(X_train, truncation=True, max_length=512, padding="max_length")
    logger.info("Tokenizing Devign val, Devign test, and LLMVul holdout (truncation=512, dynamic batch eval)...")
    va_enc = tokenizer(X_val, truncation=True, max_length=512, padding=False)
    te_enc = tokenizer(X_test, truncation=True, max_length=512, padding=False)
    ll_enc = tokenizer(X_llmvul, truncation=True, max_length=512, padding=False)

    train_ds = FixedTrainDataset(tr_enc["input_ids"], tr_enc["attention_mask"], y_train)
    val_ds = DynamicEvalDataset(va_enc["input_ids"], va_enc["attention_mask"], y_val)
    test_ds = DynamicEvalDataset(te_enc["input_ids"], te_enc["attention_mask"], y_test)
    ll_ds = DynamicEvalDataset(ll_enc["input_ids"], ll_enc["attention_mask"], y_llmvul)

    val_loader = DataLoader(val_ds, batch_size=args.eval_batch, shuffle=False, collate_fn=collate_eval)
    test_loader = DataLoader(test_ds, batch_size=args.eval_batch, shuffle=False, collate_fn=collate_eval)
    ll_loader = DataLoader(ll_ds, batch_size=args.eval_batch, shuffle=False, collate_fn=collate_eval)

    results_path = ROOT / "results/metrics/codebert_sweep_results.json"
    ckpt_root = ROOT / "results/checkpoints/codebert_sweep"
    selected_model_dir = ROOT / "results/models/codebert_paper_selected"
    ckpt_root.mkdir(parents=True, exist_ok=True)

    sweep_data: Dict[str, Any] = {"runs": {}}
    if not args.dry_run and results_path.exists():
        try:
            sweep_data = json.loads(results_path.read_text(encoding="utf-8"))
            logger.info(f"Loaded existing sweep progress for LRs: {list(sweep_data.get('runs', {}).keys())}")
        except Exception:
            sweep_data = {"runs": {}}

    total_sweep_start = time.time()

    for lr in args.lrs:
        lr_key = f"{lr:.0e}" if lr in (2e-5, 3e-5, 5e-5) else str(lr)
        if not args.dry_run and lr_key in sweep_data["runs"] and sweep_data["runs"][lr_key].get("completed"):
            logger.info(f"[SKIP] LR={lr_key} already completed.")
            continue

        logger.info("-" * 72)
        logger.info(f"Training CodeBERT with lr = {lr} ({lr_key}) for {args.epochs} epochs")
        logger.info("-" * 72)

        set_all_seeds(args.seed)
        train_loader = DataLoader(train_ds, batch_size=args.micro_batch, shuffle=True)

        model = AutoModelForSequenceClassification.from_pretrained(
            "microsoft/codebert-base", num_labels=2, local_files_only=True
        ).to(device)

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
        updates_per_epoch = (len(train_loader) + args.grad_accum - 1) // args.grad_accum
        total_steps = updates_per_epoch * args.epochs
        warmup_steps = int(0.10 * total_steps)
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
        )
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

        lr_ckpt_dir = ckpt_root / f"lr_{lr_key}"
        lr_ckpt_dir.mkdir(parents=True, exist_ok=True)
        best_pt = lr_ckpt_dir / "best_model.pt"

        best_val_macro_f1 = -1.0
        best_epoch = 0
        best_val_metrics: Dict[str, Any] = {}
        history: List[Dict[str, Any]] = []
        run_t0 = time.time()

        for epoch in range(1, args.epochs + 1):
            model.train()
            optimizer.zero_grad()
            epoch_loss = 0.0
            ep_t0 = time.time()

            for step, batch in enumerate(train_loader, 1):
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)

                with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                    loss = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels).loss
                    scaled_loss = loss / args.grad_accum

                scaler.scale(scaled_loss).backward()
                epoch_loss += loss.item()

                if step % args.grad_accum == 0 or step == len(train_loader):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()
                    scheduler.step()

                if step % 400 == 0 or step == len(train_loader):
                    elapsed = time.time() - ep_t0
                    logger.info(
                        f"[{lr_key}] Epoch {epoch}/{args.epochs} | Step {step}/{len(train_loader)} "
                        f"({step / max(elapsed, 1e-6):.1f} steps/s) | Loss: {epoch_loss / step:.4f}"
                    )

            avg_loss = epoch_loss / len(train_loader)
            val_metrics = evaluate_model(model, val_loader, device)
            ep_min = (time.time() - ep_t0) / 60.0
            logger.info(
                f"[{lr_key}] Epoch {epoch} Done ({ep_min:.2f} min) | TrainLoss={avg_loss:.4f} | "
                f"Val Acc={val_metrics['accuracy']:.4f} | Val MacroF1={val_metrics['macro_f1']:.4f} | "
                f"Val FNR={val_metrics['fnr']:.4f} | Val AUC={val_metrics['roc_auc']:.4f}"
            )

            history.append({
                "epoch": epoch,
                "train_loss": round(avg_loss, 6),
                "epoch_minutes": round(ep_min, 2),
                "val_metrics": val_metrics,
            })

            if val_metrics["macro_f1"] > best_val_macro_f1:
                best_val_macro_f1 = val_metrics["macro_f1"]
                best_epoch = epoch
                best_val_metrics = val_metrics
                torch.save(model.state_dict(), best_pt)
                logger.info(f"  [+] New best checkpoint for {lr_key} at epoch {epoch} (Val MacroF1={best_val_macro_f1:.4f})")

        run_min = (time.time() - run_t0) / 60.0
        sweep_data["runs"][lr_key] = {
            "lr": lr,
            "completed": True,
            "training_minutes": round(run_min, 2),
            "best_epoch": best_epoch,
            "best_val_metrics": best_val_metrics,
            "checkpoint_path": str(best_pt.relative_to(ROOT)),
            "history": history,
        }
        if not args.dry_run:
            results_path.write_text(json.dumps(sweep_data, indent=2), encoding="utf-8")
            logger.info(f"Saved sweep checkpoint progress to {results_path}")

        del model, optimizer, scheduler, scaler
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Select winning configuration across LRs strictly by validation Macro F1
    best_lr_key = max(
        sweep_data["runs"].keys(),
        key=lambda k: sweep_data["runs"][k]["best_val_metrics"]["macro_f1"],
    )
    best_run = sweep_data["runs"][best_lr_key]
    best_pt_path = ROOT / best_run["checkpoint_path"]

    logger.info("=" * 72)
    logger.info(
        f"SELECTED CONFIGURATION: lr={best_lr_key}, best_epoch={best_run['best_epoch']}, "
        f"Val MacroF1={best_run['best_val_metrics']['macro_f1']:.4f}"
    )
    logger.info(f"Loading fine-tuned checkpoint from verified path: {best_pt_path}")

    best_model = AutoModelForSequenceClassification.from_pretrained(
        "microsoft/codebert-base", num_labels=2, local_files_only=True
    ).to(device)
    state_dict = torch.load(best_pt_path, map_location=device, weights_only=True)
    best_model.load_state_dict(state_dict)
    best_model.eval()
    logger.info("[CONFIRMED] Loaded fine-tuned checkpoint weights successfully (not base weights).")

    e1_metrics = evaluate_model(best_model, test_loader, device)
    e2_metrics = evaluate_model(best_model, ll_loader, device)

    logger.info(
        f"E1 (Devign Test)    : Acc={e1_metrics['accuracy']:.4f} | Prec={e1_metrics['precision']:.4f} | "
        f"Rec={e1_metrics['recall']:.4f} | MacroF1={e1_metrics['macro_f1']:.4f} | "
        f"FNR={e1_metrics['fnr']:.4f} | AUC={e1_metrics['roc_auc']:.4f} | CM={e1_metrics['confusion_matrix']}"
    )
    logger.info(
        f"E2 (LLMVul Holdout) : Acc={e2_metrics['accuracy']:.4f} | Prec={e2_metrics['precision']:.4f} | "
        f"Rec={e2_metrics['recall']:.4f} | MacroF1={e2_metrics['macro_f1']:.4f} | "
        f"FNR={e2_metrics['fnr']:.4f} | AUC={e2_metrics['roc_auc']:.4f} | CM={e2_metrics['confusion_matrix']}"
    )

    if not args.dry_run:
        selected_model_dir.mkdir(parents=True, exist_ok=True)
        best_model.save_pretrained(selected_model_dir)
        tokenizer.save_pretrained(selected_model_dir)
        logger.info(f"Exported selected Hugging Face model to {selected_model_dir}")

        plot_lr_curves(sweep_data["runs"], ROOT / "results/figures/codebert_lr_curves.png")
        plot_e1_e2_cm(
            e1_metrics["confusion_matrix"],
            e2_metrics["confusion_matrix"],
            ROOT / "results/figures/e1_e2_confusion_matrices.png",
        )

        sweep_data["selected"] = {
            "lr_key": best_lr_key,
            "lr": best_run["lr"],
            "best_epoch": best_run["best_epoch"],
            "checkpoint_loaded_verified": True,
            "checkpoint_path": str(best_pt_path.relative_to(ROOT)),
            "exported_hf_dir": str(selected_model_dir.relative_to(ROOT)),
            "E1_devign_test": e1_metrics,
            "E2_llmvul_holdout": e2_metrics,
            "total_sweep_minutes": round((time.time() - total_sweep_start) / 60.0, 2),
        }
        results_path.write_text(json.dumps(sweep_data, indent=2), encoding="utf-8")
        logger.info(f"Complete hyperparameter sweep & E1/E2 evaluation saved to {results_path}")


if __name__ == "__main__":
    main()
