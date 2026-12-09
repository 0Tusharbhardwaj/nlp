# Verified Experimental Data for Research Paper (Anaconda GPU Execution)

**Paper Title:** *Vulnerability Detection in LLM-Attributed Source Code: A Cross-Dataset Evaluation of a Fine-Tuned CodeBERT Detector*  
**Generated From Local Anaconda Environment (`nlp_gpu`):** 2026-12-09  
**Source Result Files:**
- `results/metrics/codebert_sweep_results.json`
- `results/metrics/paper_audit_and_baselines.json`
- `results/figures/codebert_lr_curves.png`
- `results/figures/e1_e2_confusion_matrices.png`

---

## 1. Section III-E & Table II — Updated Configuration Note

- **CodeBERT Hardware Adjustment for Local GPU:** Because local experiments ran on an NVIDIA GeForce RTX 3050 6 GB Laptop GPU, micro-batch size was set to `8` with `4` gradient accumulation steps, keeping the **effective batch size identical at 32** (`8 × 4 = 32`), with FP16 mixed precision, `max_length = 512`, `10%` linear warm-up, linear decay, `5` epochs, and `seed = 42`.
- **TF-IDF + LR Selected Regularization:** Validation grid search over $C \in \{0.1, 0.5, 1.0, 2.0, 5.0\}$ selected **$C = 0.5$** (`Val Macro F1 = 0.6188`; vs. `0.6098` at 0.1, `0.6181` at 1.0, `0.6182` at 2.0, `0.6116` at 5.0).

---

## 2. Section III-F & III-G — Ready-to-Paste Text (Replaces `[TBD]`s)

**Section III-F Replacement:**
> CodeBERT is trained on the Devign training split (`21,854` functions), applying `seed = 42`. The model is evaluated on the validation split (`2,732` functions) after every epoch, and the checkpoint with the highest validation Macro F1 is saved and restored at the end of training; E1 and E2 both load that saved checkpoint. To assess sensitivity to learning rate, three values ($2 \times 10^{-5}$, $3 \times 10^{-5}$, and $5 \times 10^{-5}$) are trained for 5 epochs under identical settings, and the configuration achieving the highest validation Macro F1 ($3 \times 10^{-5}$, epoch 4, Validation Macro F1 = `0.6514`) is selected and exported to `results/models/codebert_paper_selected` for final E1 and E2 evaluation. The regularization strength $C$ of the LR baseline is chosen from the grid in Table II in the same way ($C = 0.5$ selected). The test splits are used only after selection.

**Section III-G Replacement:**
> Experiments were run locally in an Anaconda GPU environment (`nlp_gpu`) equipped with an **NVIDIA GeForce RTX 3050 6GB Laptop GPU**, **Python 3.11.18**, **PyTorch 2.6.0+cu124**, **Transformers 5.22.1**, and **scikit-learn 1.9.1**. Each 5-epoch CodeBERT fine-tuning run took approximately **1.21 hours** (`72.37–72.66` minutes, ~`14.5` minutes per epoch), for a total sweep duration of **3.65 hours** (`218.85` minutes) across all three learning rates including final evaluation. All random seeds are fixed to 42.

---

## 3. Section IV-A — Exact Truncation Audit on Unmodified Full Splits (Replaces `[TBD]`)

Computed directly with `microsoft/codebert-base` BPE tokenizer (`add_special_tokens=True`, unmodified raw function text):

| Cohort Split | Total Functions ($N$) | Exceeding 512 BPE Tokens | Share Exceeding 512 | Reaching $\ge 512$ Tokens | Median BPE Length | Max BPE Length |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Devign Train** | 21,854 | 10,501 | **48.05%** | 10,513 (48.11%) | 482 | 90,860 |
| **Devign Validation** | 2,732 | 1,323 | **48.43%** | 1,324 (48.46%) | 485 | 86,455 |
| **Devign Test** | 2,732 | 1,352 | **49.49%** | 1,354 (49.56%) | 505 | 90,788 |
| **Devign Combined** | 27,318 | 13,176 | **48.23%** | — | — | — |
| **LLMVul Holdout** | 4,120 | 962 | **23.35%** | 963 (23.37%) | 218 | 4,265 |

**Ready-to-paste sentence for Section IV-A:**
> Computed across the unmodified full splits with CodeBERT's BPE tokenizer (including special tokens), **48.05%** of Devign training functions (`10,501 / 21,854`), **48.43%** of validation functions (`1,323 / 2,732`), **49.49%** of test functions (`1,352 / 2,732`), and **48.23%** of the combined Devign benchmark (`13,176 / 27,318`) exceed the 512-token limit (compared to **23.35%**, or `962 / 4,120`, in the LLMVul holdout).

---

## 4. Section IV-B & Table IV — Validation Performance of CodeBERT Configurations (Replaces `[TBD]`)

### Table IV. Validation Performance of CodeBERT Configurations ($N = 2,732$)

| Learning rate | Best Epoch | Train Loss (at Best Epoch) | Val Accuracy | Val Macro F1 | Val FNR | Val ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| $2 \times 10^{-5}$ | 5 | 0.4393 | 0.6629 | 0.6446 | 0.4979 | 0.7293 |
| **$3 \times 10^{-5}$ (Selected)** | **4** | **0.4536** | **0.6673** | **0.6514** | **0.4777** | **0.7357** |
| $5 \times 10^{-5}$ | 4 | 0.4437 | 0.6570 | 0.6498 | 0.4094 | 0.7339 |

### Full Per-Epoch Curve Data (Plotted in `results/figures/codebert_lr_curves.png`)

| Learning Rate | Epoch 1 (Loss / Val F1) | Epoch 2 (Loss / Val F1) | Epoch 3 (Loss / Val F1) | Epoch 4 (Loss / Val F1) | Epoch 5 (Loss / Val F1) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| $2 \times 10^{-5}$ | 0.6554 / 0.5544 | 0.5980 / 0.6257 | 0.5469 / 0.6343 | 0.4873 / 0.6437 | 0.4393 / **0.6446** |
| $3 \times 10^{-5}$ | 0.6557 / 0.5344 | 0.5974 / 0.6410 | 0.5325 / 0.6396 | 0.4536 / **0.6514** | 0.3905 / 0.6412 |
| $5 \times 10^{-5}$ | 0.6538 / 0.5015 | 0.6024 / 0.6445 | 0.5339 / 0.6462 | 0.4437 / **0.6498** | 0.3586 / 0.6360 |

**Ready-to-paste text for Section IV-B:**
> Table IV compares the three candidate learning rates on the Devign validation split. Validation Macro F1 peaks at epoch 4 for both $3 \times 10^{-5}$ (`0.6514`) and $5 \times 10^{-5}$ (`0.6498`), whereas $2 \times 10^{-5}$ reaches `0.6446` at epoch 5. We therefore select **$3 \times 10^{-5}$ at epoch 4** (Validation Accuracy `0.6673`, Macro F1 `0.6514`, FNR `0.4777`, ROC-AUC `0.7357`) for all subsequent test evaluations. Fig. [X] (`results/figures/codebert_lr_curves.png`) illustrates the training loss decay and validation Macro F1 trajectories across all 5 epochs.

---

## 5. Section IV-C & IV-D — Table V & Fig. 2 (Selected `lr = 3e-5`, Epoch 4 Checkpoint)

*(Updated from the selected Anaconda checkpoint in `results/models/codebert_paper_selected`; confusion matrices plotted in `results/figures/e1_e2_confusion_matrices.png`.)*

### Table V. CodeBERT Test Results (Vulnerable Class Positive)

| Metric | E1: Devign test | E2: LLMVul holdout |
| :--- | :---: | :---: |
| Functions | 2,732 | 4,120 |
| Accuracy | **0.6376** | **0.1165** |
| Precision | **0.6298** | **0.0905** |
| Recall | **0.5124** | **0.9945** |
| Macro F1 | **0.6272** | **0.1134** |
| FNR | **0.4876** | **0.0055** |
| ROC-AUC | **0.7176** | **0.7394** |
| Predicted vulnerable | **1,021 (37.4%)** | **4,000 (97.1%)** |
| Confusion Matrix (`TN / FP / FN / TP`) | `1,099 / 378 / 612 / 643` | `118 / 3,638 / 2 / 362` |

**Key narrative updates for Sections IV-C & IV-D:**
- **E1 (Devign test):** The selected model achieves **63.76% Accuracy**, **0.6272 Macro F1**, and **0.7176 ROC-AUC**. It labels `1,021` functions (`37.4%`) as vulnerable and misses `612` of `1,255` vulnerable functions (`FNR = 48.76%`, `FP = 378`, `TN = 1,099`, `TP = 643`).
- **E2 (LLMVul holdout):** On the repository-disjoint LLMVul holdout (`N = 4,120`), the model flags `4,000` of `4,120` functions (`97.1%`) as vulnerable (`TN = 118, FP = 3,638, FN = 2, TP = 362`). Recall is `99.45%` (`FNR = 0.55%`), but precision falls to `9.05%` and accuracy falls by `52.11` percentage points to `11.65%`. Macro F1 drops by **0.5138** (**51.38 percentage points**, `0.6272` $\rightarrow$ `0.1134`), while ROC-AUC stays at **0.7394**, confirming that ranking power remains intact even though default-threshold (`0.5`) classification collapses under distribution shift.

---

## 6. Section IV-E & Table VI — CodeBERT vs. TF-IDF Baselines on Both Cohorts (Replaces `[TBD]`)

### Table VI. CodeBERT and TF-IDF Baselines on Both Cohorts

| Cohort | Model | Accuracy | Macro F1 | FNR | ROC-AUC | Confusion Matrix (`TN / FP / FN / TP`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **E1 (Devign test)** | TF-IDF + LR ($C=0.5$) | 0.6193 | 0.6192 | **0.3442** | 0.6784 | `869 / 608 / 432 / 823` |
| **E1 (Devign test)** | TF-IDF + SVM (calibrated) | 0.5966 | 0.5872 | 0.5147 | 0.6633 | `1,021 / 456 / 646 / 609` |
| **E1 (Devign test)** | **CodeBERT (`lr=3e-5`, Ep. 4)** | **0.6376** | **0.6272** | 0.4876 | **0.7176** | `1,099 / 378 / 612 / 643` |
| **E2 (LLMVul holdout)** | TF-IDF + LR ($C=0.5$) | 0.6444 | **0.5028** | 0.3736 | 0.7004 | `2,427 / 1,329 / 136 / 228` |
| **E2 (LLMVul holdout)** | TF-IDF + SVM (calibrated) | **0.6854** | 0.4940 | 0.6016 | 0.5812 | `2,679 / 1,077 / 219 / 145` |
| **E2 (LLMVul holdout)** | **CodeBERT (`lr=3e-5`, Ep. 4)** | 0.1165 | 0.1134 | **0.0055** | **0.7394** | `118 / 3,638 / 2 / 362` |

**Ready-to-paste text for Section IV-E:**
> Table VI compares the selected CodeBERT model against both TF-IDF baselines on E1 and E2. On **E1 (Devign test)**, CodeBERT outperforms TF-IDF + LR and TF-IDF + SVM on Accuracy (`0.6376` vs. `0.6193` and `0.5966`), Macro F1 (`0.6272` vs. `0.6192` and `0.5872`), and ROC-AUC (`0.7176` vs. `0.6784` and `0.6633`), although TF-IDF + LR achieves a lower FNR (`0.3442` vs. `0.4876`) by predicting vulnerable more aggressively (`1,431` vs. `1,021` positives). On **E2 (LLMVul holdout)**, CodeBERT retains the strongest ranking score (`0.7394` ROC-AUC vs. `0.7004` LR and `0.5812` SVM), yet both TF-IDF baselines avoid CodeBERT's default-threshold collapse (`0.5028` and `0.4940` Macro F1 vs. `0.1134`, and `0.6444`/`0.6854` Accuracy vs. `0.1165`). Even so, classical precision on E2 remains low (`0.1464` for LR and `0.1187` for SVM), confirming that neither representation transfers cleanly across the domain and base-rate shift without recalibration or target-domain adaptation.

---

## 7. Section IV-F (Table VII), IV-G, and Section V Updates

- **Table VII Row Update (`This work, E1` & `E1 -> E2`):**
  - `This work, E1`: `Devign test, selected lr=3e-5 (seed 42)` | Accuracy: **63.76%** (vs. CodeXGLUE CodeBERT `62.08%`)
  - `This work, E1 -> E2`: `Devign test -> LLMVul holdout` | Macro F1: **`0.627 -> 0.113`** | ROC-AUC: **`0.718 -> 0.739`**
- **Section IV-G Checkpoint Verification (`[TBD]`):**
  - Confirmed directly from the run log (`results/metrics/codebert_sweep_results.json`): the exact fine-tuned checkpoint (`results/checkpoints/codebert_sweep/lr_3e-05/best_model.pt`, exported to `results/models/codebert_paper_selected`) was loaded (`checkpoint_loaded_verified: true`) for both E1 and E2 evaluation, never falling back to the untrained base model. *(Single seed `42` was used throughout, matching Table II; multi-seed variance remains future work.)*
- **Section V Conclusion TF-IDF Sentence (`[TBD]`):**
  - > Classical TF-IDF baselines trailed CodeBERT on Devign (`0.6192` LR and `0.5872` SVM Macro F1 vs. `0.6272`) and also struggled on LLMVul (`0.5028` and `0.4940` Macro F1 with `<15%` precision), though they avoided CodeBERT's default-threshold collapse (`0.1134` Macro F1) while trailing CodeBERT in threshold-independent ranking (`0.7394` vs. `0.7004` / `0.5812` ROC-AUC).
