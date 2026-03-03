# Text Summarization Model Selection using TOPSIS

## Overview

This project applies **TOPSIS (Technique for Order of Preference by Similarity to Ideal Solution)** to select the most suitable **pre-trained text summarization model** by jointly considering **summary quality** (ROUGE scores) and **inference efficiency** (time).

Three transformer-based models were evaluated across three diverse domains (**Sports, Politics, Medicine**) using a subset of the **sklearn 20 Newsgroups** dataset.

---

## Dataset

Due to access restrictions with standard Hugging Face datasets, we utilized the **sklearn 20 Newsgroups** dataset as a proxy for summarization tasks. We treated the **Subject** line as the reference summary and the **Body** as the article.

- **Source**: sklearn.datasets.fetch_20newsgroups
- **Domains Mapped**:
  - **Sports**: `rec.sport.baseball`, `rec.sport.hockey`
  - **Politics**: `talk.politics.misc`, `talk.politics.guns`
  - **Medicine**: `sci.med`
- **Samples Used**: 3 samples per domain for rapid prototyping and demonstration.
- **Fields**:
  - `article`: Email body content
  - `reference_summary`: Email subject line

---

## Models Evaluated

The following models were successfully evaluated:

| Model | Hugging Face ID |
|------|------------------|
| BART-Large-CNN | `facebook/bart-large-cnn` |
| DistilBART-CNN | `sshleifer/distilbart-cnn-12-6` |
| T5-Small | `t5-small` |


---

## Evaluation Criteria

| Criterion | Weight | Objective |
|---------|--------|----------|
| ROUGE-1 F1 | 0.30 | Maximize |
| ROUGE-2 F1 | 0.30 | Maximize |
| ROUGE-L F1 | 0.30 | Maximize |
| Avg Inference Time (sec) | 0.10 | Minimize |

**ROUGE** metrics capture summary quality (overlap with reference), while **inference time** reflects deployment efficiency.

---

## Results

### 1. Domain: Medicine

| Rank | Model | ROUGE-1 F1 | ROUGE-L F1 | Avg Time (sec) | TOPSIS Score |
|------|-------|------------|------------|----------------|--------------|
| 1 | **DistilBART-CNN** | 0.1301 | 0.1301 | 2.20 | **0.9950** |
| 2 | T5-Small | 0.1007 | 0.1007 | 2.17 | 0.4856 |
| 3 | BART-Large-CNN | 0.1106 | 0.1106 | 3.58 | 0.1479 |

### 2. Domain: Politics

| Rank | Model | ROUGE-1 F1 | ROUGE-L F1 | Avg Time (sec) | TOPSIS Score |
|------|-------|------------|------------|----------------|--------------|
| 1 | **DistilBART-CNN** | 0.0576 | 0.0482 | 3.09 | **1.0000** |
| 2 | BART-Large-CNN | 0.0306 | 0.0306 | 3.86 | 0.4441 |
| 3 | T5-Small | 0.0128 | 0.0128 | 3.24 | 0.0370 |

### 3. Domain: Sports

| Rank | Model | ROUGE-1 F1 | ROUGE-L F1 | Avg Time (sec) | TOPSIS Score |
|------|-------|------------|------------|----------------|--------------|
| 1 | **DistilBART-CNN** | 0.0784 | 0.0784 | 2.28 | **0.8284** |
| 2 | BART-Large-CNN | 0.0879 | 0.0758 | 3.98 | 0.7462 |
| 3 | T5-Small | 0.0684 | 0.0573 | 2.29 | 0.2437 |

---

## Visualizations

### ROUGE-1 Scores by Model
![ROUGE-1](results/plots/rouge1_score.png)

### Inference Time by Model
![Time](results/plots/inference_time.png)

### Overall TOPSIS Score
![TOPSIS](results/plots/topsis_score.png)

---

## Key Observations

- **DistilBART-CNN** consistently ranked **#1 across all domains**. It offered the best balance of high ROUGE scores and fast inference times.
- **BART-Large-CNN** often had competitive or slightly better ROUGE scores (especially in Sports) but was significantly penalized for its **slower inference time** (nearly 2x slower than DistilBART).
- **T5-Small** was the fastest model in Medicine but suffered from lower semantic quality (ROUGE scores) compared to the BART family, leading to lower rankings.
- **Domain Difficulty**: Politics summaries were the hardest for all models to generate accurately (very low ROUGE scores), likely because "Subject" lines in political emails are often vague or sarcastic compared to direct medical or sports headers.

---

## Best Model per Topic

| Domain | Best Model | Reasoning |
|--------|------------|-----------|
| **Medicine** | **DistilBART-CNN** | Highest ROUGE-1 (0.13) and very fast inference (2.2s). |
| **Politics** | **DistilBART-CNN** | Significantly outperformed others in quality score (Rank 1). |
| **Sports** | **DistilBART-CNN** | Best trade-off. BART-Large had slightly better ROUGE-1 (0.088 vs 0.078) but was much slower (4.0s vs 2.3s), dropping it to Rank 2. |

---

## Conclusion

**DistilBART-CNN (`sshleifer/distilbart-cnn-12-6`)** is the best overall model according to this TOPSIS analysis. It consistently provides the optimal efficiency-performance trade-off, making it the recommended choice for deployment across these newsgroup domains.
