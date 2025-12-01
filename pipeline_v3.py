import os
import re
import json
import logging
import numpy as np
import psycopg2
import argparse
from collections import defaultdict, Counter
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression

# --- Configuration ---
DB_DSN = 'postgresql://ueemr8ld2rv7jl:pbd758327b7bcfbf2eb04abaf31f6ef6fe52f44b274d267927767b0e0ea3b359b@ec2-34-201-142-49.compute-1.amazonaws.com:5432/dcqh91qqh57r0v'
MODEL_NAME = "all-MiniLM-L6-v2"

# --- Heuristics (Regex) ---
SIGNALS = {
    "stall": r"(?i)\b(busy|later|next quarter|follow up|schedule conflict)\b",
    "budget": r"(?i)\b(\$|price|cost|budget|expensive|quote)\b",
    "urgency": r"(?i)\b(asap|urgent|deadline|immediately|eod)\b",
    "authority": r"(?i)\b(manager|director|vp|head of|owner|chief)\b",
    # New experimental signals
    "sales_pitch": r"(?i)\b(demo|partnership|synergy|marketing|growth|boost your|optimize)\b",
    "out_of_office": r"(?i)\b(ooo|out of office|vacation|limited access|auto-reply)\b",
}

# --- Filters ---
IGNORED_DOMAINS = {
    'dropbox.com', 'canva.com', 'google.com', 'facebook.com', 'linkedin.com', 
    'twitter.com', 'instagram.com', 'pinterest.com', 'youtube.com', 'amazon.com', 
    'slack.com', 'zoom.us', 'docusign.net', 'docusign.com', 'stripe.com', 
    'paypal.com', 'notifications.hubspot.com', 'accounts.google.com', 
    'mailchimp.com', 'calendar.google.com', 'docs.google.com', 'drive.google.com',
    'asana.com', 'trello.com', 'atlassian.com', 'jira.com', 'notion.so',
    'intercom.com', 'zendesk.com', 'hubspot.com', 'salesforce.com'
}

IGNORED_PREFIXES = ('no-reply', 'noreply', 'donotreply', 'mailer-daemon', 'notification')

class IntentPipeline:
    def __init__(self):
        logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
        self.logger = logging.getLogger("IntentPipeline")
        # Suppress sentence-transformers logging
        logging.getLogger("sentence_transformers").setLevel(logging.WARNING)
        
        self.logger.info("Loading model...")
        try:
            self.model = SentenceTransformer(MODEL_NAME)
        except Exception as e:
            self.logger.error(f"Failed to load model: {e}")
            raise
            
        self.classifier = LogisticRegression(class_weight='balanced')
        # Mock training
        X_mock = np.random.rand(100, 384 + len(SIGNALS))
        y_mock = np.random.choice(["cold", "warm", "hot"], 100)
        self.classifier.fit(X_mock, y_mock)

    def preprocess(self, text):
        if not text: return ""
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

def parse_email_str(email_str):
    if not email_str: return None
    match = re.search(r'<([^>]+)>', email_str)
    if match:
        return match.group(1).lower()
    return email_str.strip().lower()

def get_domain(email):
    try:
        return email.split('@')[1].lower()
    except IndexError:
        return "unknown"

def is_junk(email, domain):
    if domain in IGNORED_DOMAINS: return True
    if any(email.startswith(p) for p in IGNORED_PREFIXES): return True
    # Heuristic: Subdomains often indicate automated systems (e.g. bounce.twitter.com)
    # But be careful, some companies use subdomains. 
    # Let's filter if it has more than 2 dots and contains 'mail' or 'notification'
    if email.count('.') > 2 and ('mail' in domain or 'notification' in domain):
        return True
    return False

def run_analysis(user_id):
    pipeline = IntentPipeline()
    
    try:
        conn = psycopg2.connect(DB_DSN)
        cursor = conn.cursor()
        
        print(f"Fetching emails for user_id={user_id}...")
        cursor.execute("SELECT id, body, metadata FROM account_message WHERE user_id = %s", (user_id,))
        rows = cursor.fetchall()
        print(f"Fetched {len(rows)} emails.")
        
        if not rows:
            print("No emails found.")
            return

        # 1. Identify Holder
        # We'll count occurrences of all emails in sender/recipient fields
        email_counts = Counter()
        
        # Data structure for processing
        processed_data = []
        
        for row in rows:
            eid, body, metadata = row
            if not metadata: continue
            
            sender = parse_email_str(metadata.get('sender', ''))
            recipient = parse_email_str(metadata.get('recipient', ''))
            
            if sender: email_counts[sender] += 1
            if recipient: email_counts[recipient] += 1
            
            processed_data.append({
                'id': eid,
                'body': body,
                'sender': sender,
                'recipient': recipient
            })

        # The holder is likely the most frequent email address
        if not email_counts:
            print("Could not identify any email addresses.")
            return
            
        holder_email = email_counts.most_common(1)[0][0]
        print(f"Identified Account Holder: {holder_email}")
        
        # 2. Group & Analyze
        domains = defaultdict(lambda: defaultdict(list))
        
        for item in processed_data:
            sender = item['sender']
            recipient = item['recipient']
            
            # Determine the "other" party
            other_email = sender if sender != holder_email else recipient
            if not other_email: continue
            
            domain = get_domain(other_email)
            
            # Filter Junk
            if is_junk(other_email, domain):
                continue
                
            intent = pipeline.predict(item['body'] or "")
            domains[domain][other_email].append(intent)
            
        # 3. Generate Report
        filename = f"{holder_email}_report.txt"
        with open(filename, 'w') as f:
            f.write("="*60 + "\n")
            f.write(f"EMAIL INTENT REPORT FOR: {holder_email}\n")
            f.write(f"User ID: {user_id}\n")
            f.write("="*60 + "\n")
            
            sorted_domains = sorted(domains.keys())
            for domain in sorted_domains:
                f.write(f"\nDOMAIN: {domain}\n")
                f.write("-" * 40 + "\n")
                
                contacts = domains[domain]
                for email, intents in contacts.items():
                    avg_score = sum(i['score'] for i in intents) / len(intents)
                    heat_counts = defaultdict(int)
                    all_signals = set()
                    
                    for i in intents:
                        heat_counts[i['heat']] += 1
                        for sig, present in i['signals'].items():
                            if present: all_signals.add(sig)
                    
                    top_heat = max(heat_counts, key=heat_counts.get)
                    
                    f.write(f"  CONTACT: {email}\n")
                    f.write(f"    - Emails Analyzed: {len(intents)}\n")
                    f.write(f"    - Primary Heat: {top_heat.upper()} (Avg Conf: {avg_score:.2f})\n")
                    f.write(f"    - Detected Signals: {', '.join(all_signals) if all_signals else 'None'}\n")
        
        print(f"Report saved to: {filename}")
        
        cursor.close()
        conn.close()
        
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("user_id", type=int, help="User ID to analyze")
    args = parser.parse_args()
    
    run_analysis(args.user_id)
