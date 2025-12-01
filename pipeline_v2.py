import os
import re
import json
import logging
import numpy as np
import psycopg2
from collections import defaultdict
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression

# --- Configuration ---
# User provided DSN
DB_DSN = 'postgresql://ueemr8ld2rv7jl:pbd758327b7bcfbf2eb04abaf31f6ef6fe52f44b274d267927767b0e0ea3b359b@ec2-34-201-142-49.compute-1.amazonaws.com:5432/dcqh91qqh57r0v'
MODEL_NAME = "all-MiniLM-L6-v2"

# --- Heuristics (Regex) ---
SIGNALS = {
    "stall": r"(?i)\b(busy|later|next quarter|follow up|schedule conflict)\b",
    "budget": r"(?i)\b(\$|price|cost|budget|expensive|quote)\b",
    "urgency": r"(?i)\b(asap|urgent|deadline|immediately|eod)\b",
    "authority": r"(?i)\b(manager|director|vp|head of|owner|chief)\b",
}

class IntentPipeline:
    def __init__(self):
        logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
        self.logger = logging.getLogger("IntentPipeline")
        self.logger.info("Loading model (this may take a moment)...")
        try:
            self.model = SentenceTransformer(MODEL_NAME)
        except Exception as e:
            self.logger.error(f"Failed to load model: {e}")
            raise
            
        # Mock classifier for demo (in prod, load from file)
        self.classifier = LogisticRegression(class_weight='balanced')
        # Train on dummy data to ensure it works
        X_mock = np.random.rand(100, 384 + len(SIGNALS))
        y_mock = np.random.choice(["cold", "warm", "hot"], 100)
        self.classifier.fit(X_mock, y_mock)
        self.logger.info("Pipeline ready.")

    def preprocess(self, text):
        if not text: return ""
        # Truncate to 256 words & strip quotes
        text = re.sub(r"(?m)^>.*$", "", text) 
        text = text.split("Sincerely,")[0].split("Best,")[0]
        return " ".join(text.split()[:256])

    def get_features(self, texts):
        embeddings = self.model.encode(texts, batch_size=32, show_progress_bar=False)
        heuristics = []
        for text in texts:
            row = [1 if re.search(p, text) else 0 for p in SIGNALS.values()]
            heuristics.append(row)
        return np.hstack([embeddings, np.array(heuristics)])

    def predict(self, text):
        clean_text = self.preprocess(text)
        if not clean_text.strip():
            return {"heat": "unknown", "score": 0.0, "signals": {}}
            
        features = self.get_features([clean_text])
        pred = self.classifier.predict(features)[0]
        prob = self.classifier.predict_proba(features).max()
        
        signals = {k: bool(re.search(v, text)) for k, v in SIGNALS.items()}
        return {
            "heat": pred,
            "score": float(f"{prob:.2f}"),
            "signals": signals
        }

def extract_email_info(metadata):
    if not metadata or 'sender' not in metadata:
        return None, None
    
    sender = metadata['sender']
    # Extract email from "Name <email@domain.com>" or just "email@domain.com"
    match = re.search(r'<([^>]+)>', sender)
    if match:
        email = match.group(1)
    else:
        email = sender.strip()
        
    # Extract domain
    try:
        domain = email.split('@')[1].lower()
    except IndexError:
        domain = "unknown"
        
    return email, domain

def generate_report():
    pipeline = IntentPipeline()
    
    try:
        conn = psycopg2.connect(DB_DSN)
        cursor = conn.cursor()
        
        print("Fetching emails...")
        cursor.execute("SELECT id, body, metadata FROM account_message WHERE user_id = 2082")
        rows = cursor.fetchall()
        print(f"Fetched {len(rows)} emails. Processing...")
        
        # Aggregation Structure
        # domains[domain][email] = [ {intent_data}, ... ]
        domains = defaultdict(lambda: defaultdict(list))
        
        for row in rows:
            eid, body, metadata = row
            email, domain = extract_email_info(metadata)
            
            if not email:
                continue
                
            intent = pipeline.predict(body or "")
            domains[domain][email].append(intent)
            
        # Print Report
        print("\n" + "="*60)
        print("EMAIL INTENT REPORT BY DOMAIN")
        print("="*60)
        
        sorted_domains = sorted(domains.keys())
        for domain in sorted_domains:
            print(f"\nDOMAIN: {domain}")
            print("-" * 40)
            
            contacts = domains[domain]
            for email, intents in contacts.items():
                # Aggregate stats
                avg_score = sum(i['score'] for i in intents) / len(intents)
                heat_counts = defaultdict(int)
                all_signals = set()
                
                for i in intents:
                    heat_counts[i['heat']] += 1
                    for sig, present in i['signals'].items():
                        if present: all_signals.add(sig)
                
                top_heat = max(heat_counts, key=heat_counts.get)
                
                print(f"  CONTACT: {email}")
                print(f"    - Emails Analyzed: {len(intents)}")
                print(f"    - Primary Heat: {top_heat.upper()} (Avg Conf: {avg_score:.2f})")
                print(f"    - Detected Signals: {', '.join(all_signals) if all_signals else 'None'}")
                
        cursor.close()
        conn.close()
        
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    generate_report()
