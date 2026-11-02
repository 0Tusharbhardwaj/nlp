"""Harmonize and prepare datasets for Domain Adaptation experiments (E3 & E4).

Normalizes schema across human-written (Devign) and AI-generated (LLMVul) datasets:
- Maps code fields ('func' -> 'code')
- Preserves integer targets (0=safe, 1=vulnerable)
- Tags domain provenance ('human' vs 'ai')
- Creates reproducible stratified validation splits
- Builds combined joint datasets for E3
"""

import json
import logging
from pathlib import Path
import random
from typing import Dict, List, Any

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("prepare_domain_data")

ROOT = Path(__file__).resolve().parent.parent
RAW_DEVIGN_DIR = ROOT / "datasets" / "raw" / "full" / "devign"
PROCESSED_LLMVUL_DIR = ROOT / "datasets" / "processed"
OUT_DIR = ROOT / "datasets" / "processed" / "domain_adaptation"


def load_devign(split_file: Path) -> List[Dict[str, Any]]:
    records = []
    with open(split_file, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            item = json.loads(line)
            records.append({
                "id": f"devign_{item.get('id', idx)}",
                "code": item.get("func", ""),
                "target": int(item.get("target", 0)),
                "project": item.get("project", "unknown"),
                "domain": "human",
            })
    return records


def load_llmvul(split_file: Path) -> List[Dict[str, Any]]:
    records = []
    with open(split_file, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            records.append({
                "id": str(item.get("id")),
                "code": item.get("code", ""),
                "target": int(item.get("target", 0)),
                "project": item.get("project_name", "unknown"),
                "domain": "ai",
                "ai_tool": item.get("ai_tool", "unknown"),
            })
    return records


def save_jsonl(records: List[Dict[str, Any]], out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")
    logger.info(f"Saved {len(records)} records to {out_path}")


def main():
    random.seed(42)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("Loading Devign datasets...")
    devign_train = load_devign(RAW_DEVIGN_DIR / "train.jsonl")
    devign_val = load_devign(RAW_DEVIGN_DIR / "valid.jsonl")
    devign_test = load_devign(RAW_DEVIGN_DIR / "test.jsonl")
    logger.info(f"Devign loaded - Train: {len(devign_train)}, Val: {len(devign_val)}, Test: {len(devign_test)}")

    logger.info("Loading LLMVul datasets...")
    llmvul_train_full = load_llmvul(PROCESSED_LLMVUL_DIR / "llmvul_train_clean.jsonl")
    llmvul_test = load_llmvul(PROCESSED_LLMVUL_DIR / "llmvul_test_clean.jsonl")
    logger.info(f"LLMVul loaded - Clean Train Pool: {len(llmvul_train_full)}, Holdout Test: {len(llmvul_test)}")

    # Split LLMVul Train Pool into Train (90%) and Val (10%) with stratification on target
    random.shuffle(llmvul_train_full)
    vuln_samples = [s for s in llmvul_train_full if s["target"] == 1]
    safe_samples = [s for s in llmvul_train_full if s["target"] == 0]

    val_vuln_count = int(len(vuln_samples) * 0.10)
    val_safe_count = int(len(safe_samples) * 0.10)

    llmvul_val = vuln_samples[:val_vuln_count] + safe_samples[:val_safe_count]
    llmvul_train = vuln_samples[val_vuln_count:] + safe_samples[val_safe_count:]

    random.shuffle(llmvul_train)
    random.shuffle(llmvul_val)

    logger.info(f"LLMVul Stratified Split - Train: {len(llmvul_train)} ({sum(x['target'] for x in llmvul_train)} vuln), Val: {len(llmvul_val)} ({sum(x['target'] for x in llmvul_val)} vuln)")

    # Save individual domain splits
    save_jsonl(devign_train, OUT_DIR / "devign_train.jsonl")
    save_jsonl(devign_val, OUT_DIR / "devign_val.jsonl")
    save_jsonl(devign_test, OUT_DIR / "devign_test.jsonl")

    save_jsonl(llmvul_train, OUT_DIR / "llmvul_train.jsonl")
    save_jsonl(llmvul_val, OUT_DIR / "llmvul_val.jsonl")
    save_jsonl(llmvul_test, OUT_DIR / "llmvul_test.jsonl")

    # Build Joint Dataset for E3
    joint_train = devign_train + llmvul_train
    random.shuffle(joint_train)
    joint_val = devign_val + llmvul_val
    random.shuffle(joint_val)

    save_jsonl(joint_train, OUT_DIR / "joint_train.jsonl")
    save_jsonl(joint_val, OUT_DIR / "joint_val.jsonl")

    manifest = {
        "devign_train": len(devign_train),
        "devign_val": len(devign_val),
        "devign_test": len(devign_test),
        "llmvul_train": len(llmvul_train),
        "llmvul_val": len(llmvul_val),
        "llmvul_test": len(llmvul_test),
        "joint_train": len(joint_train),
        "joint_val": len(joint_val),
    }

    manifest_path = OUT_DIR / "domain_adaptation_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    logger.info(f"Manifest written to {manifest_path}:\n{json.dumps(manifest, indent=2)}")


if __name__ == "__main__":
    main()

