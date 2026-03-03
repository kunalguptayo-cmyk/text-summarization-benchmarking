import pandas as pd
import numpy as np
from pathlib import Path

root = Path(__file__).resolve().parents[1]
results_dir = root / "results"
metrics_file = results_dir / "metrics_summary.csv"

if not metrics_file.exists():
    print("metrics_summary.csv not found")
    exit(1)

df = pd.read_csv(metrics_file)

# Criteria: 
# 1. ROUGE1 (Benefit)
# 2. ROUGE2 (Benefit)
# 3. ROUGEL (Benefit)
# 4. InferenceTime (Cost)
weights = [0.3, 0.3, 0.3, 0.1]
is_benefit = [True, True, True, False]

def topsis_score(group):
    # Normalize
    cols = ['ROUGE1', 'ROUGE2', 'ROUGEL', 'InferenceTime']
    matrix = group[cols].values
    
    # Vector Normalization
    denom = np.sqrt((matrix**2).sum(axis=0))
    denom[denom == 0] = 1.0 # Avoid division by zero
    norm_matrix = matrix / denom
    
    # Weighted Normalization
    weighted_matrix = norm_matrix * weights
    
    # Ideal Best and Worst
    ideal_best = []
    ideal_worst = []
    
    for i in range(len(cols)):
        if is_benefit[i]:
            ideal_best.append(max(weighted_matrix[:, i]))
            ideal_worst.append(min(weighted_matrix[:, i]))
        else:
            ideal_best.append(min(weighted_matrix[:, i]))
            ideal_worst.append(max(weighted_matrix[:, i]))
            
    # Euclidean Distance
    dist_best = np.sqrt(((weighted_matrix - ideal_best)**2).sum(axis=1))
    dist_worst = np.sqrt(((weighted_matrix - ideal_worst)**2).sum(axis=1))
    
    # Performance Score
    score = dist_worst / (dist_best + dist_worst)
    return score

final_dfs = []

print("Calculating TOPSIS rankings per domain...")
for domain, group in df.groupby('Domain'):
    group = group.copy()
    scores = topsis_score(group)
    group['TOPSIS_Score'] = scores
    group['Rank'] = group['TOPSIS_Score'].rank(ascending=False)
    final_dfs.append(group.sort_values('Rank'))

final_df = pd.concat(final_dfs)
final_df.to_csv(results_dir / "topsis_ranking.csv", index=False)
print("Saved topsis_ranking.csv")
print(final_df[['Domain', 'Model', 'TOPSIS_Score', 'Rank']])