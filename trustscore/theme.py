from __future__ import annotations


PALETTE = {
    "midnight": "#070A12",
    "panel": "#0B1220",
    "border": "#1B2A44",
    "text": "#EAF0FF",
    "muted": "#93A4C7",
    "cyan": "#30D5FF",
    "violet": "#8B5CFF",
    "success": "#2EE59D",
    "warning": "#FFC24B",
    "danger": "#FF4D6D",
}


def global_css() -> str:
    p = PALETTE
    return f"""
<style>
  :root {{
    --midnight: {p["midnight"]};
    --panel: {p["panel"]};
    --border: {p["border"]};
    --text: {p["text"]};
    --muted: {p["muted"]};
    --cyan: {p["cyan"]};
    --violet: {p["violet"]};
    --success: {p["success"]};
    --warning: {p["warning"]};
    --danger: {p["danger"]};
  }}

  html, body, [data-testid="stAppViewContainer"] {{
    background: radial-gradient(1200px 600px at 25% -10%, rgba(48,213,255,0.10), transparent 60%),
                radial-gradient(900px 500px at 80% 0%, rgba(139,92,255,0.12), transparent 55%),
                var(--midnight);
    color: var(--text);
  }}

  /* Soften default header bar / decoration but keep it clickable */
  [data-testid="stHeader"], [data-testid="stToolbar"] {{
    background: transparent !important;
    box-shadow: none !important;
  }}
  [data-testid="stDecoration"] {{
    display: none !important;
  }}

  [data-testid="stSidebar"] {{
    background: linear-gradient(180deg, rgba(11,18,32,0.85), rgba(7,10,18,0.85));
    border-right: 1px solid rgba(27,42,68,0.65);
    backdrop-filter: blur(10px);
  }}

  .block-container {{
    padding-top: 1.2rem;
    padding-bottom: 2.2rem;
    max-width: 1400px;
  }}

  h1, h2, h3 {{
    letter-spacing: -0.02em;
  }}

  /* Cards */
  .ts-card {{
    background: linear-gradient(180deg, rgba(11,18,32,0.90), rgba(11,18,32,0.70));
    border: 1px solid rgba(27,42,68,0.70);
    border-radius: 16px;
    padding: 14px 16px;
    box-shadow: 0 18px 60px rgba(0,0,0,0.35);
  }}

  .ts-card:hover {{
    border-color: rgba(48,213,255,0.45);
  }}

  /* KPI */
  .ts-kpi {{
    display: flex;
    gap: 10px;
    align-items: baseline;
    justify-content: space-between;
  }}
  .ts-kpi .label {{
    color: var(--muted);
    font-size: 0.86rem;
  }}
  .ts-kpi .value {{
    font-size: 1.55rem;
    font-weight: 700;
  }}
  .ts-kpi .delta {{
    font-size: 0.86rem;
    color: var(--muted);
  }}

  /* Badges */
  .ts-badge {{
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 6px 10px;
    border-radius: 999px;
    border: 1px solid rgba(27,42,68,0.70);
    background: rgba(11,18,32,0.75);
    font-size: 0.86rem;
    color: var(--text);
  }}
  .dot {{
    width: 8px; height: 8px; border-radius: 99px;
    background: var(--cyan);
    box-shadow: 0 0 0 3px rgba(48,213,255,0.14);
  }}
  .dot.safe {{ background: var(--success); box-shadow: 0 0 0 3px rgba(46,229,157,0.16); }}
  .dot.review {{ background: var(--warning); box-shadow: 0 0 0 3px rgba(255,194,75,0.16); }}
  .dot.risk {{ background: var(--danger); box-shadow: 0 0 0 3px rgba(255,77,109,0.16); }}

  /* Evidence chips */
  .ts-chip {{
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 7px 10px;
    border-radius: 999px;
    border: 1px solid rgba(27,42,68,0.70);
    background: rgba(7,10,18,0.30);
    color: var(--text);
    font-size: 0.86rem;
    margin-right: 8px;
    margin-bottom: 8px;
  }}
  .ts-chip .sev {{
    width: 7px; height: 7px; border-radius: 99px;
    background: var(--muted);
  }}
  .ts-chip.sev1 .sev {{ background: var(--success); }}
  .ts-chip.sev2 .sev {{ background: var(--warning); }}
  .ts-chip.sev3 .sev {{ background: var(--danger); }}

  /* Table tweaks */
  [data-testid="stDataFrame"] {{
    border: 1px solid rgba(27,42,68,0.55);
    border-radius: 16px;
    overflow: hidden;
  }}

  /* Buttons */
  .stButton>button {{
    border-radius: 12px;
    border: 1px solid rgba(27,42,68,0.70);
    background: linear-gradient(180deg, rgba(48,213,255,0.12), rgba(11,18,32,0.85));
    color: var(--text);
    padding: 0.55rem 0.9rem;
  }}
  .stButton>button:hover {{
    border-color: rgba(48,213,255,0.55);
    background: linear-gradient(180deg, rgba(48,213,255,0.18), rgba(11,18,32,0.85));
  }}

  /* Inputs */
  [data-baseweb="input"] input, [data-baseweb="textarea"] textarea {{
    background: rgba(11,18,32,0.75) !important;
    border: 1px solid rgba(27,42,68,0.70) !important;
    color: var(--text) !important;
    border-radius: 12px !important;
  }}
</style>
"""

