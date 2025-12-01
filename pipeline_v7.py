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
from dateutil import parser as date_parser
from datetime import datetime

# --- Configuration ---
DB_DSN = 'postgresql://ueemr8ld2rv7jl:pbd758327b7bcfbf2eb04abaf31f6ef6fe52f44b274d267927767b0e0ea3b359b@ec2-34-201-142-49.compute-1.amazonaws.com:5432/dcqh91qqh57r0v'
MODEL_NAME = "all-MiniLM-L6-v2"

# --- Heuristics (Regex) ---
SIGNALS = {
    "stall": r"(?i)\b(busy|later|next quarter|follow up|schedule conflict)\b",
    "budget": r"(?i)\b(\$|price|cost|budget|expensive|quote)\b",
    "urgency": r"(?i)\b(asap|urgent|deadline|immediately|eod)\b",
    "authority": r"(?i)\b(manager|director|vp|head of|owner|chief)\b",
    "sales_pitch": r"(?i)\b(demo|partnership|synergy|marketing|growth|boost your|optimize|unsub|subscribe)\b",
    "out_of_office": r"(?i)\b(ooo|out of office|vacation|limited access|auto-reply)\b",
    # New Signal: Form Submissions / Applications
    "form_submission": r"(?i)\b(new submission|form submission|application received|new lead|contact request|quote request|message from your website|via your website|new application|job application)\b",
}

# --- Filters ---
IGNORED_DOMAINS = {
    'dropbox.com', 'canva.com', 'google.com', 'facebook.com', 'linkedin.com', 
    'twitter.com', 'instagram.com', 'pinterest.com', 'youtube.com', 'amazon.com', 
    'slack.com', 'zoom.us', 'docusign.net', 'docusign.com', 'stripe.com', 
    'paypal.com', 'hubspot.com', 'salesforce.com', 'mailchimp.com', 
    'asana.com', 'trello.com', 'atlassian.com', 'jira.com', 'notion.so',
    'intercom.com', 'zendesk.com', 'convertkit.com', 'adobe.com', 
    'chase.com', 'lucid.co', 'calendly.com', 'okta.com', 'office365.com',
    'microsoft.com', 'apple.com', 'godaddy.com', 'wix.com', 'squarespace.com',
    'shopify.com', 'wordpress.com', 'zoom.us', 'webex.com', 'ringcentral.com'
}

IGNORED_PREFIXES = ('no-reply', 'noreply', 'donotreply', 'mailer-daemon', 'notification', 'support', 'billing', 'invoice')

class IntentPipeline:
    def __init__(self):
        logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
        self.logger = logging.getLogger("IntentPipeline")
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
            return {"heat": "unknown", "score": 0.0, "signals": {}, "snippets": {}}
            
        features = self.get_features([clean_text])
        pred = self.classifier.predict(features)[0]
        prob = self.classifier.predict_proba(features).max()
        
        signals = {}
        snippets = {}
        
        for k, v in SIGNALS.items():
            match = re.search(v, text)
            if match:
                signals[k] = True
                snippets[k] = match.group(0) # Capture the specific word/phrase
            else:
                signals[k] = False
                
        return {
            "heat": pred,
            "score": float(f"{prob:.2f}"),
            "signals": signals,
            "snippets": snippets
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
    if any(domain.endswith(d) for d in IGNORED_DOMAINS): return True
    if any(email.startswith(p) for p in IGNORED_PREFIXES): return True
    if email.count('.') > 2 and ('mail' in domain or 'notification' in domain or 'bounces' in domain):
        return True
    return False

def parse_date(date_str):
    try:
        return date_parser.parse(date_str)
    except:
        return datetime.min.replace(tzinfo=None) # Fallback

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
        email_counts = Counter()
        processed_data = []
        
        for row in rows:
            eid, body, metadata = row
            if not metadata: continue
            
            sender = parse_email_str(metadata.get('sender', ''))
            recipient = parse_email_str(metadata.get('recipient', ''))
            date_str = metadata.get('date', '')
            
            if sender: email_counts[sender] += 1
            if recipient: email_counts[recipient] += 1
            
            processed_data.append({
                'id': eid,
                'body': body,
                'sender': sender,
                'recipient': recipient,
                'date': date_str
            })

        if not email_counts:
            print("Could not identify any email addresses.")
            return
            
        holder_email = email_counts.most_common(1)[0][0]
        print(f"Identified Account Holder: {holder_email}")
        
        # 2. Group & Analyze
        domains = defaultdict(lambda: defaultdict(list))
        
        for item in processed_data:
            sender = item['sender']
            
            # STRICT FILTER: Only analyze if the sender is NOT the holder.
            if sender == holder_email:
                continue
                
            contact_email = sender
            domain = get_domain(contact_email)
            
            # Note: We might want to relax is_junk for form submissions if they come from "noreply@website.com"
            # But for now, let's keep it strict and see if we catch things.
            # Actually, let's allow "noreply" IF it has "form_submission" signal.
            # We can't know the signal before prediction.
            # So we predict first, then filter? No, that's slow.
            # Let's just run prediction on everything that isn't a known BAD domain.
            # We will relax the prefix check for this specific run.
            
            is_ignored_domain = any(domain.endswith(d) for d in IGNORED_DOMAINS)
            if is_ignored_domain:
                continue
                
            intent = pipeline.predict(item['body'] or "")
            
            # Add date to intent object for sorting later
            intent['date_obj'] = parse_date(item['date'])
            intent['date_str'] = item['date']
            
            domains[domain][contact_email].append(intent)
            
        # 3. Generate Report
        filename = f"{holder_email}_report_v5.txt"
        
        hot_leads = []
        form_submissions = []
        all_contacts_formatted = []
        
        sorted_domains = sorted(domains.keys())
        for domain in sorted_domains:
            contacts = domains[domain]
            for email, intents in contacts.items():
                intents.sort(key=lambda x: x['date_obj'], reverse=True)
                last_email_date = intents[0]['date_str']
                
                avg_score = sum(i['score'] for i in intents) / len(intents)
                heat_counts = defaultdict(int)
                all_signals = set()
                all_snippets = defaultdict(set)
                
                for i in intents:
                    heat_counts[i['heat']] += 1
                    for sig, present in i['signals'].items():
                        if present: 
                            all_signals.add(sig)
                            if 'snippets' in i and sig in i['snippets']:
                                all_snippets[sig].add(i['snippets'][sig])
                
                top_heat = max(heat_counts, key=heat_counts.get)
                
                snippet_str = ""
                if all_snippets:
                    snippet_parts = []
                    for sig, words in all_snippets.items():
                        words_list = list(words)[:3]
                        snippet_parts.append(f"{sig}: [{', '.join(words_list)}]")
                    snippet_str = " | ".join(snippet_parts)
                else:
                    snippet_str = "None"

                contact_str = f"  CONTACT: {email}\n"
                contact_str += f"    - Last Email: {last_email_date}\n"
                contact_str += f"    - Inbound Emails: {len(intents)}\n"
                contact_str += f"    - Primary Heat: {top_heat.upper()} (Avg Conf: {avg_score:.2f})\n"
                contact_str += f"    - Signals Found: {snippet_str}\n"
                
                all_contacts_formatted.append((domain, contact_str))
                
                is_hot = (top_heat == 'hot' or (top_heat == 'warm' and ('budget' in all_signals or 'urgency' in all_signals)))
                is_salesy = 'sales_pitch' in all_signals
                is_form = 'form_submission' in all_signals
                
                if is_form:
                    form_submissions.append((avg_score, domain, contact_str))
                elif is_hot and not is_salesy:
                    hot_leads.append((avg_score, domain, contact_str))

        hot_leads.sort(key=lambda x: x[0], reverse=True)
        form_submissions.sort(key=lambda x: x[0], reverse=True)

        with open(filename, 'w') as f:
            f.write("="*60 + "\n")
            f.write(f"EMAIL INTENT REPORT FOR: {holder_email}\n")
            f.write(f"User ID: {user_id}\n")
            f.write("NOTE: Analysis limited to INBOUND emails only.\n")
            f.write("="*60 + "\n\n")
            
            # SECTION 0: FORM SUBMISSIONS
            f.write("*"*60 + "\n")
            f.write("POTENTIAL FORM SUBMISSIONS / APPLICATIONS\n")
            f.write("*"*60 + "\n")
            
            if not form_submissions:
                f.write("No form submissions or applications detected.\n")
            else:
                for score, domain, contact_str in form_submissions:
                    f.write(f"\nDOMAIN: {domain}\n")
                    f.write(contact_str)
            
            f.write("\n\n")
            
            # SECTION 1: HOT LEADS
            f.write("*"*60 + "\n")
            f.write("HOT LEADS (High Priority, No Sales Pitch)\n")
            f.write("*"*60 + "\n")
            
            if not hot_leads:
                f.write("No hot leads identified matching strict criteria.\n")
            else:
                for score, domain, contact_str in hot_leads:
                    f.write(f"\nDOMAIN: {domain}\n")
                    f.write(contact_str)
            
            f.write("\n\n")
            
            # SECTION 2: ALL CONTACTS
            f.write("="*60 + "\n")
            f.write("ALL CONTACTS (Alphabetical by Domain)\n")
            f.write("="*60 + "\n")
            
            current_domain = None
            for domain, contact_str in all_contacts_formatted:
                if domain != current_domain:
                    f.write(f"\nDOMAIN: {domain}\n")
                    f.write("-" * 40 + "\n")
                    current_domain = domain
                f.write(contact_str)
        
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
