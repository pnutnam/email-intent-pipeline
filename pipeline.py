import os
import re
import json
import logging
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
import psycopg2
from psycopg2.extras import execute_batch

# --- Configuration ---
DB_DSN = os.getenv("DB_DSN", "dbname=postgres user=postgres")
MODEL_NAME = "all-MiniLM-L6-v2"
BATCH_SIZE = 1000

# --- Heuristics (Regex) ---
SIGNALS = {
    "stall": r"(?i)\b(busy|later|next quarter|follow up|schedule conflict)\b",
    "budget": r"(?i)\b(\$|price|cost|budget|expensive|quote)\b",
    "urgency": r"(?i)\b(asap|urgent|deadline|immediately|eod)\b",
    "authority": r"(?i)\b(manager|director|vp|head of|owner|chief)\b",
}

# --- 1. Architect & NLP Agent: Minimal Class ---
class IntentPipeline:
    def __init__(self):
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger("IntentPipeline")
        self.logger.info("Loading model...")
        self.model = SentenceTransformer(MODEL_NAME)
        # Simple classifier (mocked training for this script, in prod load from pickle)
        self.classifier = LogisticRegression(class_weight='balanced')
        # Mock training with random data to make it functional for demo
        X_mock = np.random.rand(100, 384 + len(SIGNALS))
        y_mock = np.random.choice(["cold", "warm", "hot"], 100)
        self.classifier.fit(X_mock, y_mock)
        self.logger.info("Pipeline ready.")

    def preprocess(self, text):
        # Truncate to 256 words (approx first 256 tokens) & strip quotes
        text = re.sub(r"(?m)^>.*$", "", text) # Remove quoted lines
        text = text.split("Sincerely,")[0].split("Best,")[0] # Strip signature
        return " ".join(text.split()[:256])

    def get_features(self, texts):
        # Dense: Embeddings
        embeddings = self.model.encode(texts, batch_size=32, show_progress_bar=False)
        # Sparse: Heuristics
        heuristics = []
        for text in texts:
            row = [1 if re.search(p, text) else 0 for p in SIGNALS.values()]
            heuristics.append(row)
        return np.hstack([embeddings, np.array(heuristics)])

    def process_batch(self, emails):
        # emails: list of (id, body)
        clean_texts = [self.preprocess(e[1]) for e in emails]
        features = self.get_features(clean_texts)
        
        preds = self.classifier.predict(features)
        probs = self.classifier.predict_proba(features).max(axis=1)
        
        results = []
        for i, (eid, orig_text) in enumerate(emails):
            # Extract specific signals for JSON
            signals = {k: bool(re.search(v, orig_text)) for k, v in SIGNALS.items()}
            fingerprint = {
                "heat": preds[i],
                "score": float(f"{probs[i]:.2f}"),
                "signals": signals
            }
            results.append((json.dumps(fingerprint), eid))
        return results

# --- 2. Data & Integration Agent: Execution Flow ---
def run_pipeline():
    pipeline = IntentPipeline()
    conn = psycopg2.connect(DB_DSN)
    cursor = conn.cursor()
    
    while True:
        # Fetch
        cursor.execute("SELECT id, body FROM emails WHERE fingerprint IS NULL LIMIT %s", (BATCH_SIZE,))
        rows = cursor.fetchall()
        if not rows:
            break
            
        # Process
        updates = pipeline.process_batch(rows)
        
        # Write Back
        execute_batch(cursor, "UPDATE emails SET fingerprint = %s WHERE id = %s", updates)
        conn.commit()
        logging.info(f"Processed {len(rows)} emails.")

    cursor.close()
    conn.close()

if __name__ == "__main__":
    # In a real run, we'd call run_pipeline()
    # For this artifact, we just print that it's ready.
    print("Minimal Viable Intent Pipeline Ready.")
