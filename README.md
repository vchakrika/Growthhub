## Trust Score — Fake Account Risk Engine (Stunning UI Demo)

A premium, dark-first Trust & Safety dashboard that scans accounts, assigns a **Trust Score**, explains *why* (evidence + “reason codes”), visualizes campaign spikes, and provides an operator **Assistant** with replay/audit notes.

### What you get
- **Dashboard**: KPIs + trends + campaign spike callouts
- **Account Scanner**: single + batch scan, risk tiers, bulk actions
- **Case Detail**: Trust Score gauge, evidence chips, waterfall-style drivers, timeline replay
- **Risk Heatmap**: time × cohort heatmap with drilldowns
- **Assistant**: explanation, recommended action, audit note generator

### Run
1) Create a venv (recommended)
2) Install dependencies

```bash
pip install -r requirements.txt
```

3) Start the app

```bash
streamlit run app.py
```

### Optional: run the API (FastAPI)

```bash
uvicorn backend.main:app --reload --port 8000
```

Then visit:
- `http://localhost:8000/health`
- `http://localhost:8000/docs`

### Notes
- This is a **demo-grade** implementation with a lightweight ML-style scoring engine and explainability visualization.
- It is structured so you can later plug in real platform signals + a trained model without rewriting the UI.

"# EUREKATHON26" 
"# EUREKATHON26" 
