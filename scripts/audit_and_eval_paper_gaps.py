"""Verify existing CodeBERT checkpoint, run TF-IDF baselines on E1 & E2,
and compute exact CodeBERT BPE truncation rates on unmodified full splits.
"""

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.svm import LinearSVC
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent


def compute_metrics(y_true, y_pred, y_prob):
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


def main():
    print("=" * 70)
    print("1. LOADING UNMODIFIED FULL SPLITS")
    print("=" * 70)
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

    print(f"Devign Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")
    print(f"LLMVul Holdout: {len(X_llmvul)}")

    # ------------------------------------------------------------------
    # 2. Exact CodeBERT BPE Truncation Audit on Unmodified Splits
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("2. EXACT CODEBERT BPE TRUNCATION AUDIT (UNMODIFIED FULL SPLITS)")
    print("=" * 70)
    tokenizer = AutoTokenizer.from_pretrained("microsoft/codebert-base", use_fast=True)

    truncation_stats = {}
    for name, texts in [
        ("devign_train", X_train),
        ("devign_val", X_val),
        ("devign_test", X_test),
        ("llmvul_holdout", X_llmvul),
    ]:
        # Count full BPE token length including [CLS] and [SEP]
        lengths = []
        batch_sz = 1000
        for i in range(0, len(texts), batch_sz):
            enc = tokenizer(texts[i : i + batch_sz], truncation=False, add_special_tokens=True)
            lengths.extend(len(ids) for ids in enc["input_ids"])
        arr = np.array(lengths)
        exceed_512 = int(np.sum(arr > 512))
        reach_512 = int(np.sum(arr >= 512))
        pct_exceed = float(exceed_512 / len(arr) * 100)
        pct_reach = float(reach_512 / len(arr) * 100)
        truncation_stats[name] = {
            "count": len(arr),
            "exceed_512_count": exceed_512,
            "exceed_512_pct": round(pct_exceed, 2),
            "reach_or_exceed_512_count": reach_512,
            "reach_or_exceed_512_pct": round(pct_reach, 2),
            "median_bpe_tokens": float(np.median(arr)),
            "p90_bpe_tokens": float(np.percentile(arr, 90)),
            "max_bpe_tokens": int(np.max(arr)),
        }
        print(
            f"{name:15s}: N={len(arr):6d} | >512: {exceed_512:5d} ({pct_exceed:.2f}%) | "
            f">=512: {reach_512:5d} ({pct_reach:.2f}%) | Median={np.median(arr):.0f} | Max={np.max(arr)}"
        )

    # Combined Devign (27,318)
    dev_all_exceed = sum(truncation_stats[k]["exceed_512_count"] for k in ["devign_train", "devign_val", "devign_test"])
    dev_all_total = sum(truncation_stats[k]["count"] for k in ["devign_train", "devign_val", "devign_test"])
    truncation_stats["devign_all"] = {
        "count": dev_all_total,
        "exceed_512_count": dev_all_exceed,
        "exceed_512_pct": round(dev_all_exceed / dev_all_total * 100, 2),
    }
    print(f"Devign All     : N={dev_all_total:6d} | >512: {dev_all_exceed:5d} ({dev_all_exceed/dev_all_total*100:.2f}%)")

    # ------------------------------------------------------------------
    # 3. Classical TF-IDF Baselines (Fresh Run in Anaconda sklearn)
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("3. CLASSICAL TF-IDF BASELINES (FIT IN ANACONDA)")
    print("=" * 70)
    t0 = time.time()
    vectorizer = TfidfVectorizer(
        token_pattern=r"\b\w+\b",
        ngram_range=(1, 2),
        max_features=50000,
        min_df=3,
        sublinear_tf=True,
    )
    X_tr_vec = vectorizer.fit_transform(X_train)
    X_va_vec = vectorizer.transform(X_val)
    X_te_vec = vectorizer.transform(X_test)
    X_ll_vec = vectorizer.transform(X_llmvul)
    print(f"TF-IDF vectorized in {time.time()-t0:.2f}s | Vocab={len(vectorizer.vocabulary_)}")

    # LR hyperparameter search on validation
    lr_search = []
    best_c, best_val_mf1 = 1.0, -1.0
    for c in [0.1, 0.5, 1.0, 2.0, 5.0]:
        clf = LogisticRegression(C=c, max_iter=1000, class_weight="balanced", random_state=42)
        clf.fit(X_tr_vec, y_train)
        vp = clf.predict(X_va_vec)
        mf1 = f1_score(y_val, vp, average="macro")
        lr_search.append({"C": c, "val_macro_f1": round(float(mf1), 4)})
        print(f"  LR C={c}: Val Macro F1={mf1:.4f}")
        if mf1 > best_val_mf1:
            best_val_mf1 = mf1
            best_c = c

    lr_model = LogisticRegression(C=best_c, max_iter=1000, class_weight="balanced", random_state=42)
    lr_model.fit(X_tr_vec, y_train)

    base_svm = LinearSVC(C=1.0, max_iter=2000, class_weight="balanced", random_state=42)
    svm_model = CalibratedClassifierCV(base_svm, cv=3)
    svm_model.fit(X_tr_vec, y_train)

    baseline_results = {
        "lr_selected_c": best_c,
        "lr_val_search": lr_search,
        "E1_devign_test": {
            "tfidf_lr": compute_metrics(y_test, lr_model.predict(X_te_vec), lr_model.predict_proba(X_te_vec)[:, 1]),
            "tfidf_svm": compute_metrics(y_test, svm_model.predict(X_te_vec), svm_model.predict_proba(X_te_vec)[:, 1]),
        },
        "E2_llmvul_holdout": {
            "tfidf_lr": compute_metrics(y_llmvul, lr_model.predict(X_ll_vec), lr_model.predict_proba(X_ll_vec)[:, 1]),
            "tfidf_svm": compute_metrics(y_llmvul, svm_model.predict(X_ll_vec), svm_model.predict_proba(X_ll_vec)[:, 1]),
        },
    }

    for cohort in ["E1_devign_test", "E2_llmvul_holdout"]:
        print(f"\n--- {cohort} ---")
        for mname, m in baseline_results[cohort].items():
            print(
                f"{mname:10s}: Acc={m['accuracy']:.4f} | Prec={m['precision']:.4f} | Rec={m['recall']:.4f} | "
                f"MacroF1={m['macro_f1']:.4f} | FNR={m['fnr']:.4f} | AUC={m['roc_auc']:.4f} | CM={m['confusion_matrix']}"
            )

    # ------------------------------------------------------------------
    # 4. Verify Existing Fine-Tuned CodeBERT Checkpoint (codebert_devign_full)
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("4. VERIFY EXISTING CODEBERT CHECKPOINT (codebert_devign_full)")
    print("=" * 70)
    ckpt_path = ROOT / "results/models/codebert_devign_full"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cb_tok = AutoTokenizer.from_pretrained(str(ckpt_path), local_files_only=True)
    cb_model = AutoModelForSequenceClassification.from_pretrained(str(ckpt_path), local_files_only=True).to(device)
    cb_model.eval()

    def eval_codebert(texts, labels, desc):
        preds, probs = [], []
        bs = 32
        for i in range(0, len(texts), bs):
            enc = cb_tok(texts[i : i + bs], truncation=True, max_length=512, padding=True, return_tensors="pt").to(device)
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                logits = cb_model(**enc).logits
                p = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
                pr = torch.argmax(logits, dim=-1).cpu().numpy()
                probs.extend(p.tolist())
                preds.extend(pr.tolist())
        m = compute_metrics(labels, preds, probs)
        print(
            f"{desc:20s}: Acc={m['accuracy']:.4f} | Prec={m['precision']:.4f} | Rec={m['recall']:.4f} | "
            f"MacroF1={m['macro_f1']:.4f} | FNR={m['fnr']:.4f} | AUC={m['roc_auc']:.4f} | CM={m['confusion_matrix']}"
        )
        return m

    cb_e1 = eval_codebert(X_test, y_test, "CodeBERT E1 (Devign)")
    cb_e2 = eval_codebert(X_llmvul, y_llmvul, "CodeBERT E2 (LLMVul)")

    out = {
        "truncation_bpe_512": truncation_stats,
        "baselines": baseline_results,
        "existing_codebert_devign_full": {
            "checkpoint_path": str(ckpt_path.relative_to(ROOT)),
            "E1_devign_test": cb_e1,
            "E2_llmvul_holdout": cb_e2,
        },
    }
    out_path = ROOT / "results/metrics/paper_audit_and_baselines.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved audit + baseline metrics to {out_path}")


if __name__ == "__main__":
    main()
