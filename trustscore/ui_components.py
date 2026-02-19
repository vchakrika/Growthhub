from __future__ import annotations

from typing import Any, Dict, Iterable, Literal, Tuple

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .theme import PALETTE

RiskTier = Literal["Safe", "Review", "High Risk"]


def card(html: str) -> None:
    st.markdown(f"<div class='ts-card'>{html}</div>", unsafe_allow_html=True)


def badge(tier: RiskTier, confidence: float | None = None) -> str:
    dot = "safe" if tier == "Safe" else "review" if tier == "Review" else "risk"
    conf = ""
    if confidence is not None:
        conf = f"<span style='color: var(--muted); margin-left: 6px'>conf {confidence:.0%}</span>"
    return f"<span class='ts-badge'><span class='dot {dot}'></span><b>{tier}</b>{conf}</span>"


def evidence_chips(reasons: Iterable[Dict[str, Any]]) -> str:
    chunks = []
    for r in reasons:
        sev = int(r.get("severity", 1))
        name = str(r.get("name", "Signal"))
        detail = str(r.get("detail", ""))
        chunks.append(
            f"<span class='ts-chip sev{sev}' title='{detail}'><span class='sev'></span><b>{name}</b></span>"
        )
    return "".join(chunks)


def kpi_card(label: str, value: str, delta: str, accent: str = "cyan") -> None:
    color = PALETTE.get(accent, PALETTE["cyan"])
    html = f"""
      <div class='ts-kpi'>
        <div>
          <div class='label'>{label}</div>
          <div class='value' style='color:{color}'>{value}</div>
        </div>
        <div class='delta'>{delta}</div>
      </div>
    """
    card(html)


def trust_gauge(score: int, tier: RiskTier) -> go.Figure:
    bar = PALETTE["success"] if tier == "Safe" else PALETTE["warning"] if tier == "Review" else PALETTE["danger"]
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"font": {"color": PALETTE["text"], "size": 46}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": PALETTE["muted"]},
                "bar": {"color": bar, "thickness": 0.28},
                "bgcolor": "rgba(0,0,0,0)",
                "borderwidth": 1,
                "bordercolor": "rgba(27,42,68,0.65)",
                "steps": [
                    {"range": [0, 35], "color": "rgba(255,77,109,0.18)"},
                    {"range": [35, 70], "color": "rgba(255,194,75,0.14)"},
                    {"range": [70, 100], "color": "rgba(46,229,157,0.12)"},
                ],
                "threshold": {"line": {"color": PALETTE["cyan"], "width": 3}, "thickness": 0.8, "value": score},
            },
            title={"text": "Trust Score", "font": {"color": PALETTE["muted"], "size": 14}},
        )
    )
    fig.update_layout(
        height=260,
        margin=dict(l=12, r=12, t=42, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": PALETTE["text"]},
    )
    return fig


def waterfall_drivers(reasons: list[dict[str, Any]]) -> go.Figure:
    # Use contributions for a demo waterfall (sorted, top 7).
    rr = [r for r in reasons if r.get("contribution", 0.0) > 0]
    rr = sorted(rr, key=lambda x: float(x.get("contribution", 0.0)), reverse=True)[:7]
    names = [r["name"] for r in rr][::-1]
    contrib = [float(r.get("contribution", 0.0)) for r in rr][::-1]
    colors = []
    for r in rr[::-1]:
        sev = int(r.get("severity", 1))
        colors.append(PALETTE["danger"] if sev == 3 else PALETTE["warning"] if sev == 2 else PALETTE["muted"])

    fig = go.Figure(
        go.Bar(
            x=contrib,
            y=names,
            orientation="h",
            marker_color=colors,
            hovertemplate="%{y}<br>driver=%{x:.2f}<extra></extra>",
        )
    )
    fig.update_layout(
        height=320,
        margin=dict(l=8, r=8, t=28, b=18),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(showgrid=True, gridcolor="rgba(27,42,68,0.35)", zeroline=False, color=PALETTE["muted"]),
        yaxis=dict(color=PALETTE["text"]),
        title=dict(text="Top Risk Drivers (case-level)", x=0.02, font=dict(color=PALETTE["muted"], size=14)),
    )
    return fig


def heatmap(df: pd.DataFrame, time_col: str, value_col: str, cohort_col: str) -> go.Figure:
    piv = df.pivot_table(index=cohort_col, columns=time_col, values=value_col, aggfunc="mean").fillna(0)
    fig = go.Figure(
        data=go.Heatmap(
            z=piv.values,
            x=[str(x) for x in piv.columns],
            y=[str(y) for y in piv.index],
            colorscale=[
                [0.0, "rgba(46,229,157,0.15)"],
                [0.5, "rgba(255,194,75,0.20)"],
                [1.0, "rgba(255,77,109,0.32)"],
            ],
            hovertemplate="cohort=%{y}<br>time=%{x}<br>risk=%{z:.2f}<extra></extra>",
        )
    )
    fig.update_layout(
        height=420,
        margin=dict(l=10, r=10, t=30, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        title=dict(text="Risk Heatmap (campaign visibility)", x=0.02, font=dict(color=PALETTE["muted"], size=14)),
        xaxis=dict(color=PALETTE["muted"]),
        yaxis=dict(color=PALETTE["muted"]),
    )
    return fig


def assistant_response(tier: RiskTier, reasons: list[dict[str, Any]]) -> Tuple[str, str]:
    top = [r["name"] for r in reasons if r.get("name")][:3]
    why = " • ".join(top) if top else "No dominant drivers surfaced."
    if tier == "High Risk":
        action = "Block (or lock) + trigger webhook, open case, export audit note."
        tone = "Decisive"
    elif tier == "Review":
        action = "Send to human review queue + apply soft-friction (rate limits, step-up verification)."
        tone = "Cautious"
    else:
        action = "Allow; keep in shadow monitoring; re-score on new signals."
        tone = "Confident"
    summary = f"**{tone} recommendation:** {action}"
    detail = f"**Top drivers:** {why}"
    return summary, detail


def audit_note(account_id: str, handle: str, tier: RiskTier, trust_score: int, prob_fake: float, reasons: list[dict[str, Any]]) -> str:
    top = [r["name"] for r in reasons if r.get("name")][:5]
    reasons_txt = "; ".join(top) if top else "No dominant drivers."
    return (
        f"Case Note — {account_id} (@{handle})\n"
        f"Decision: {tier}\n"
        f"Trust Score: {trust_score}/100 | Risk: {prob_fake:.2f}\n"
        f"Primary reasons: {reasons_txt}\n"
        f"Operator action: __________________________\n"
        f"Follow-up: ________________________________\n"
    )

