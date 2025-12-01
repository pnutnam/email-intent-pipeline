# Email Intent Pipeline

A lightweight, CPU-friendly pipeline to ingest emails from Postgres, analyze them for intent (Hot Lead, Stall, Budget, Urgency), and generate actionable reports.

## Features

* **Lightweight NLP**: Uses `intfloat/e5-small-v2` (or `all-MiniLM-L6-v2`) for fast, CPU-based embedding.
* **Heuristic Signal Detection**: Regex-based detection for:
  * **Hot Signals**: Urgency, Budget, Authority.
  * **Cold Signals**: Stall, Out of Office.
  * **Spam/Sales**: Sales pitches, Newsletters.
  * **Automated**: Form submissions, Applications.
* **Inbound-Only Analysis**: Strictly filters out outbound emails to analyze only what contacts are saying to you.
* **Date-Aware**: Tracks the last email date to prioritize recent leads.
* **Callable API**: Includes a simple Python function `email_report(user_id, start_date)` for easy integration.

## Installation

1. **Clone the repository**:

    ```bash
    git clone https://github.com/pnutnam/email-intent-pipeline.git
    cd email-intent-pipeline
    ```

2. **Create a virtual environment**:

    ```bash
    python3 -m venv venv
    source venv/bin/activate
    ```

3. **Install dependencies**:

    ```bash
    pip install psycopg2-binary sentence-transformers scikit-learn python-dateutil numpy
    ```

## Configuration

Open `email_report.py` (or the relevant pipeline script) and configure the following:

* **Database Connection**: Set `DB_DSN` to your Postgres connection string.

    ```python
    DB_DSN = 'postgresql://user:pass@host:port/dbname'
    ```

* **Spam Filters**: Add domains to `IGNORED_DOMAINS` to exclude them from analysis.
* **Model**: Switch between `intfloat/e5-small-v2` (recommended) and `all-MiniLM-L6-v2` by changing `MODEL_NAME`.

## Usage

### 1. Generating a Report (CLI)

You can run the report generator directly from the command line:

```bash
# Analyze all emails for user 2025
python email_report.py 2025

# Analyze emails for user 2025 starting from a specific date
python email_report.py 2025 "2025-11-01"
```

### 2. Using as a Python Module

Import the function into your own scripts:

```python
from email_report import email_report

# Generate the report string
report = email_report(user_id=2025, start_date="2025-10-01")

# Print or save
print(report)
```

## Output Explanation

The report is divided into three actionable sections:

### 1. Potential Form Submissions

Identifies automated leads from website forms or job applications.

* *Look for*: "New Submission", "Application Received".

### 2. Hot Leads

High-priority human contacts who are **not** trying to sell you something.

* *Criteria*: Classified as WARM/HOT + contains Budget/Urgency signals + NO Sales Pitch signals.

### 3. All Contacts

A complete list of all analyzed contacts, grouped by domain.

* *Includes*: Last email date, inbound count, primary heat, and specific signal snippets (e.g., `budget: [price, cost]`).

## File Structure

* `email_report.py`: **Main entry point**. The clean, callable function.
* `pipeline_v*.py`: Development versions showing the evolution of the pipeline (useful for debugging or understanding the logic).
* `pipeline_e5.py` / `pipeline_minilm.py`: Benchmark scripts for model comparison.

## License

MIT
