import pandas as pd
from sklearn.datasets import fetch_20newsgroups
from pathlib import Path
import re

root = Path(__file__).resolve().parents[1]
data_dir = root / "data"

# Ensure directories exist
for d in ["sports", "politics", "medicine"]:
    (data_dir / d).mkdir(parents=True, exist_ok=True)

def parse_newsgroup_item(text):
    """
    Extracts Subject as reference summary and the rest as article.
    """
    lines = text.split('\n')
    subject = ""
    body_lines = []
    
    in_header = True
    for line in lines:
        if in_header:
            if line.startswith("Subject:"):
                subject = line.replace("Subject:", "").strip()
            if line.strip() == "":
                in_header = False
        else:
            body_lines.append(line)
            
    body = "\n".join(body_lines).strip()
    
    # Fallback if subject is empty or body is empty
    if not subject:
        subject = "Summary not available" # Should not happen often
    if not body:
        body = text # Fallback to full text
        
    return body, subject

def save_sklearn_domain(categories, domain_name, count=20):
    print(f"Loading {domain_name} from sklearn 20newsgroups...")
    try:
        newsgroups = fetch_20newsgroups(subset='train', categories=categories, remove=('headers', 'footers', 'quotes'))
        # Note: remove=('headers') removes the Subject line! 
        # So we have to load WITH headers to get the Subject, then clean manually.
        
        # Reload with headers to capture Subject
        newsgroups_full = fetch_20newsgroups(subset='train', categories=categories, remove=(), shuffle=True, random_state=42)
        
        data = []
        for i in range(min(len(newsgroups_full.data), count)):
            text = newsgroups_full.data[i]
            body, subject = parse_newsgroup_item(text)
            
            # Clean body slightly
            body = re.sub(r'From:.*', '', body)
            body = re.sub(r'Organization:.*', '', body)
            body = body.strip()
            
            if len(body) > 100: # Ensure decent length
                data.append({
                    "article": body[:3000], # Truncate likely
                    "reference_summary": subject
                })
                
        df = pd.DataFrame(data)
        df.to_csv(data_dir / domain_name / f"sample_{domain_name}.csv", index=False)
        print(f"Saved {len(df)} samples for {domain_name}")
        
    except Exception as e:
        print(f"Failed to load {domain_name}: {e}")

# Sports
save_sklearn_domain(['rec.sport.baseball', 'rec.sport.hockey'], 'sports')

# Politics
save_sklearn_domain(['talk.politics.misc', 'talk.politics.guns'], 'politics')

# Medicine
save_sklearn_domain(['sci.med'], 'medicine')