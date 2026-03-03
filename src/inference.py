import time
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from pathlib import Path
from tqdm import tqdm

root = Path(__file__).resolve().parents[1]
data_dir = root / "data"
results_dir = root / "results"
results_dir.mkdir(exist_ok=True)

models = [
    "facebook/bart-large-cnn",
    "google/pegasus-cnn_dailymail",
    "sshleifer/distilbart-cnn-12-6",
    "t5-small",
    "google/pegasus-pubmed"
]

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

records = []

for domain in ["sports", "politics", "medicine"]:
    print(f"\nProcessing Domain: {domain}")
    input_file = data_dir / domain / f"sample_{domain}.csv"
    if not input_file.exists():
        print(f"Skipping {domain}, file not found.")
        continue
        
    df = pd.read_csv(input_file)
    # Ensure we limit to 3 samples max just in case
    df = df.head(3)
    
    texts = df["article"].tolist()
    refs = df["reference_summary"].tolist()

    for model_id in models:
        print(f"  Running Model: {model_id}")
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_id)
            model = AutoModelForSeq2SeqLM.from_pretrained(model_id).to(device)
            
            # Batch processing would be faster, but let's do loop for simplicity and safety
            model_records = []
            
            start_total = time.time()
            for i, text in enumerate(tqdm(texts, desc=f"    Inferencing {model_id.split('/')[-1]}")):
                # Truncate input to model's max length (usually 1024 or 512)
                inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=1024).to(device)
                
                # Generate
                start_sample = time.time()
                outputs = model.generate(inputs["input_ids"], max_length=150, min_length=40, length_penalty=2.0, num_beams=4, early_stopping=True)
                inference_time = time.time() - start_sample
                
                summary = tokenizer.decode(outputs[0], skip_special_tokens=True)
                
                records.append({
                    "Model": model_id,
                    "Domain": domain,
                    "Article": text,
                    "Reference": refs[i],
                    "Generated": summary,
                    "InferenceTime": inference_time
                })
            
        except Exception as e:
            print(f"    Error with model {model_id}: {e}")

# Save full results
out_df = pd.DataFrame(records)
out_file = results_dir / "generated_summaries.csv"
out_df.to_csv(out_file, index=False)
print(f"\nSaved {len(out_df)} records to {out_file}")
