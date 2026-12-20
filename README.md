# NEXORA — AI-Powered IT Support Analytics Platform

NEXORA is a portfolio MVP that analyzes IT support ticket records, visualizes operational trends, and uses a supervised machine-learning text classifier to predict the likely category of a newly described issue.

## Features

- Dark, responsive Streamlit dashboard
- Overview KPIs and interactive Plotly charts
- Ticket explorer with category, priority and status filters
- CSV upload and filtered CSV export
- TF-IDF + Logistic Regression issue-category classifier
- Model validation accuracy display and confidence indicator
- Automated descriptive insights
- Included synthetic sample ticket dataset

## Important data note

`data/sample_tickets.csv` contains **synthetic demonstration records** created for this portfolio project. It is not real company data. Model results are only as useful as the quality and representativeness of the labeled data. Do not upload confidential company, employee or customer information.

## Requirements

- Python 3.11 or 3.12 recommended for a predictable package setup
- VS Code (or another Python editor)
- Internet connection for the initial package installation

## Setup on Windows (PowerShell)

Open the NEXORA folder in VS Code, then run:

```powershell
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

If Python 3.12 is not installed, install it from https://www.python.org/downloads/ and reopen VS Code. If PowerShell blocks activation, run this once in the current terminal, then activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
```

## Run the app

```powershell
streamlit run app.py
```

Streamlit will print a local address, usually `http://localhost:8501`. Open it in your browser.

## CSV format

Uploaded CSV files must include these columns:

- `ticket_id`
- `created_date`
- `department`
- `description`
- `category`
- `priority`
- `status`
- `resolution_hours`
- `technician`

The included sample CSV is available from the app's **Data & Guide** page.

## How the ML classifier works

The app trains a TF-IDF text vectorizer and Logistic Regression classifier using the labeled descriptions and categories in the currently loaded dataset. It holds out part of the data for a simple validation accuracy estimate. This is a learning/demo baseline, not a production-grade IT triage model. Before real deployment, use a larger permissioned dataset, evaluate precision/recall/F1 per category, check class imbalance and data leakage, and keep a human technician in the decision loop.

## Suggested future improvements

1. Add precision, recall, F1-score and confusion-matrix reporting.
2. Add technician assignment and ticket lifecycle workflows.
3. Persist tickets in a database instead of CSV.
4. Add authentication and role-based access control.
5. Add a reviewed knowledge base for troubleshooting recommendations.
6. Deploy the app and document its limitations and evaluation results.

## Portfolio description

**NEXORA — AI-Powered IT Support Analytics Platform:** Built an interactive IT support analytics dashboard using Python, Pandas, Scikit-learn and Streamlit. The application explores support incidents, visualizes ticket trends and uses TF-IDF with Logistic Regression to classify issue descriptions into IT support categories.
