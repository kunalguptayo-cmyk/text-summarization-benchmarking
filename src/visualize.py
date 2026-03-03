import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path

root = Path(__file__).resolve().parents[1]
results_dir = root / "results"
plot_dir = results_dir / "plots"
plot_dir.mkdir(exist_ok=True)

metrics_file = results_dir / "metrics_summary.csv"

if not metrics_file.exists():
    print("metrics_summary.csv not found")
    exit(1)

df = pd.read_csv(metrics_file)

# Set theme
sns.set_theme(style="whitegrid")

# 1. ROUGE-1 Scores by Model
plt.figure(figsize=(10, 6))
sns.barplot(data=df, x="ROUGE1", y="Model", hue="Domain", orient="h")
plt.title("ROUGE-1 F1 Scores by Model & Domain")
plt.tight_layout()
plt.savefig(plot_dir / "rouge1_score.png")
plt.close()

# 2. ROUGE-L Scores by Model
plt.figure(figsize=(10, 6))
sns.barplot(data=df, x="ROUGEL", y="Model", hue="Domain", orient="h")
plt.title("ROUGE-L F1 Scores by Model & Domain")
plt.tight_layout()
plt.savefig(plot_dir / "rougel_score.png")
plt.close()

# 3. Inference Time
plt.figure(figsize=(10, 6))
sns.barplot(data=df, x="InferenceTime", y="Model", hue="Domain", orient="h")
plt.title("Average Inference Time by Model (seconds)")
plt.xlabel("Time (s)")
plt.tight_layout()
plt.savefig(plot_dir / "inference_time.png")
plt.close()

# 4. Overall TOPSIS Score Visualization (if available)
topsis_file = results_dir / "topsis_ranking.csv"
if topsis_file.exists():
    topsis_df = pd.read_csv(topsis_file)
    plt.figure(figsize=(10, 6))
    sns.barplot(data=topsis_df, x="TOPSIS_Score", y="Model", hue="Domain", orient="h")
    plt.title("TOPSIS Score by Model & Domain")
    plt.tight_layout()
    plt.savefig(plot_dir / "topsis_score.png")
    plt.close()

print(f"Plots saved to {plot_dir}")
