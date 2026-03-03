import pandas as pd
from rouge_score import rouge_scorer
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parents[1]
results_dir = root / "results"
input_file = results_dir / "generated_summaries.csv"

if not input_file.exists():
    print("Error: generated_summaries.csv not found.")
    exit(1)

df = pd.read_csv(input_file)
print(f"Loaded {len(df)} generated summaries.")

scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)

rouge1_scores = []
rouge2_scores = []
rougeL_scores = []

print("Calculating ROUGE scores...")
for index, row in df.iterrows():
    ref = str(row['Reference'])
    gen = str(row['Generated'])
    
    scores = scorer.score(ref, gen)
    rouge1_scores.append(scores['rouge1'].fmeasure)
    rouge2_scores.append(scores['rouge2'].fmeasure)
    rougeL_scores.append(scores['rougeL'].fmeasure)

df['ROUGE1'] = rouge1_scores
df['ROUGE2'] = rouge2_scores
df['ROUGEL'] = rougeL_scores

# Save detailed results with scores
df.to_csv(results_dir / "detailed_metrics.csv", index=False)

# Aggregate
summary = df.groupby(['Model', 'Domain']).agg({
    'InferenceTime': 'mean',
    'ROUGE1': 'mean',
    'ROUGE2': 'mean',
    'ROUGEL': 'mean'
}).reset_index()

summary.to_csv(results_dir / "metrics_summary.csv", index=False)
print("Saved aggregates to metrics_summary.csv")