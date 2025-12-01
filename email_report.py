import os
import re
import json
import logging
import numpy as np
import psycopg2
from collections import defaultdict, Counter
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from dateutil import parser as date_parser
from datetime import datetime

# --- Configuration ---
DB_DSN = 'postgresql://ueemr8ld2rv7jl:pbd758327b7bcfbf2eb04abaf31f6ef6fe52f44b274d267927767b0e0ea3b359b@ec2-34-201-142-49.compute-1.amazonaws.com:5432/dcqh91qqh57r0v'
# User preferred E5-small for better hot lead detection
MODEL_NAME = "intfloat/e5-small-v2"

# --- Heuristics (Regex) ---
SIGNALS = {
    "stall": r"(?i)\b(busy|later|next quarter|follow up|schedule conflict)\b",
    "budget": r"(?i)\b(\$|price|cost|budget|expensive|quote)\b",
    "urgency": r"(?i)\b(asap|urgent|deadline|immediately|eod)\b",
    "authority": r"(?i)\b(manager|director|vp|head of|owner|chief)\b",
    "sales_pitch": r"(?i)\b(demo|partnership|synergy|marketing|growth|boost your|optimize|unsub|subscribe)\b",
    "out_of_office": r"(?i)\b(ooo|out of office|vacation|limited access|auto-reply)\b",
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
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(IntentPipeline, cls).__new__(cls)
            cls._instance.initialize()
        return cls._instance

    def initialize(self):
        logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
        self.logger = logging.getLogger("IntentPipeline")
        logging.getLogger("sentence_transformers").setLevel(logging.WARNING)
        
        self.logger.info(f"Loading model {MODEL_NAME}...")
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
        # E5 specific prefix
        return "passage: " + " ".join(text.split()[:256])

    def get_features(self, texts):
        embeddings = self.model.encode(texts, batch_size=32, show_progress_bar=False)
        heuristics = []
        for text in texts:
            raw_text = text.replace("passage: ", "")
            row = [1 if re.search(p, raw_text) else 0 for p in SIGNALS.values()]
            heuristics.append(row)
        return np.hstack([embeddings, np.array(heuristics)])

    def predict(self, text):
        clean_text = self.preprocess(text)
        if len(clean_text) <= 9:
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
                snippets[k] = match.group(0)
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
        return datetime.min.replace(tzinfo=None)

def email_report(user_id, start_date=None):
    """
    Generates an email intent report for a given user.
    
    Args:
        user_id (int): The ID of the user to analyze.
        start_date (str or datetime, optional): The earliest date to include emails from.
                                              Defaults to None (all emails).
    
    Returns:
        str: The formatted text report.
    """
    pipeline = IntentPipeline()
    report_lines = []
    
    try:
        conn = psycopg2.connect(DB_DSN)
        cursor = conn.cursor()
        
        query = "SELECT id, body, metadata FROM account_message WHERE user_id = %s"
        params = [user_id]
        
        if start_date:
            query += " AND sent_date >= %s"
            params.append(start_date)
            
        print(f"Fetching emails for user_id={user_id} (start_date={start_date})...")
        cursor.execute(query, tuple(params))
        rows = cursor.fetchall()
        print(f"Fetched {len(rows)} emails.")
        
        if not rows:
            return "No emails found for the specified criteria."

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
            return "Could not identify any email addresses."
            
        holder_email = email_counts.most_common(1)[0][0]
        print(f"Identified Account Holder: {holder_email}")
        
        # 2. Group & Analyze
        domains = defaultdict(lambda: defaultdict(list))
        
        for item in processed_data:
            sender = item['sender']
            
            # STRICT FILTER: Only analyze if the sender is NOT the holder (Inbound only)
            if sender == holder_email:
                continue
                
            contact_email = sender
            domain = get_domain(contact_email)
            
            if is_junk(contact_email, domain):
                continue
            
            # Skip ignored domains
            if any(domain.endswith(d) for d in IGNORED_DOMAINS):
                continue
                
            intent = pipeline.predict(item['body'] or "")
            intent['date_obj'] = parse_date(item['date'])
            intent['date_str'] = item['date']
            
            domains[domain][contact_email].append(intent)
            
        # 3. Generate Report Content
        report_lines.append("="*60)
        report_lines.append(f"EMAIL INTENT REPORT FOR: {holder_email}")
        report_lines.append(f"User ID: {user_id}")
        if start_date:
            report_lines.append(f"Start Date: {start_date}")
        report_lines.append("Model: " + MODEL_NAME)
        report_lines.append("NOTE: Analysis limited to INBOUND emails only.")
        report_lines.append("="*60)
        report_lines.append("")
        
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

        # SECTION 0: FORM SUBMISSIONS
        report_lines.append("*"*60)
        report_lines.append("POTENTIAL FORM SUBMISSIONS / APPLICATIONS")
        report_lines.append("*"*60)
        
        if not form_submissions:
            report_lines.append("No form submissions or applications detected.")
        else:
            for score, domain, contact_str in form_submissions:
                report_lines.append(f"\nDOMAIN: {domain}")
                report_lines.append(contact_str.rstrip())
        
        report_lines.append("\n")
        
        # SECTION 1: HOT LEADS
        report_lines.append("*"*60)
        report_lines.append("HOT LEADS (High Priority, No Sales Pitch)")
        report_lines.append("*"*60)
        
        if not hot_leads:
            report_lines.append("No hot leads identified matching strict criteria.")
        else:
            for score, domain, contact_str in hot_leads:
                report_lines.append(f"\nDOMAIN: {domain}")
                report_lines.append(contact_str.rstrip())
        
        report_lines.append("\n")
        
        # SECTION 2: ALL CONTACTS
        report_lines.append("="*60)
        report_lines.append("ALL CONTACTS (Alphabetical by Domain)")
        report_lines.append("="*60)
        
        current_domain = None
        for domain, contact_str in all_contacts_formatted:
            if domain != current_domain:
                report_lines.append(f"\nDOMAIN: {domain}")
                report_lines.append("-" * 40)
                current_domain = domain
            report_lines.append(contact_str.rstrip())
            
        cursor.close()
        conn.close()
        
        return "\n".join(report_lines)
        
    except Exception as e:
        return f"Error generating report: {e}"

if __name__ == "__main__":
    # Example usage for testing
    import sys
    uid = int(sys.argv[1]) if len(sys.argv) > 1 else 2025
    date_arg = sys.argv[2] if len(sys.argv) > 2 else None
    
    print(email_report(uid, date_arg))
