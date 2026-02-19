from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from trustscore.data import generate_accounts, synthesize_events_for_account
from trustscore.reporting import generate_case_pdf
from trustscore.scoring import FEATURES, ScoreResult, score_account, score_dataframe, top_reasons_batch, train_demo_model
from trustscore.theme import PALETTE, global_css
from trustscore.ui_components import (
    audit_note,
    badge,
    card,
    evidence_chips,
    heatmap,
    kpi_card,
    assistant_response,
    trust_gauge,
    waterfall_drivers,
)


st.set_page_config(page_title="Trust Score — Fake Account Risk Engine", page_icon="🛡️", layout="wide")
st.markdown(global_css(), unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def _load_accounts(n: int = 2500) -> pd.DataFrame:
    df = generate_accounts(n=n, seed=7)
    df["created_at"] = pd.to_datetime(df["created_at"], utc=True)
    return df


@st.cache_resource(show_spinner=False)
def _model_bundle(df: pd.DataFrame):
    model, importances = train_demo_model(df)
    return model, importances


def _ensure_state(df: pd.DataFrame) -> None:
    if "selected_account_id" not in st.session_state:
        st.session_state.selected_account_id = df.iloc[0]["account_id"]
    if "scan_results" not in st.session_state:
        st.session_state.scan_results = pd.DataFrame()
    if "assistant_log" not in st.session_state:
        st.session_state.assistant_log = []


def _risk_color(tier: str) -> str:
    return PALETTE["success"] if tier == "Safe" else PALETTE["warning"] if tier == "Review" else PALETTE["danger"]

def _verdict_from_tier(tier: str) -> str:
    return "Fake" if tier == "High Risk" else "Maybe Fake" if tier == "Review" else "Real"


def _top_banner() -> None:
    st.markdown(
        """
<div class='ts-card' style='padding: 20px 20px 16px 20px;'>
  <div style='display:flex; flex-direction:column; align-items:center; text-align:center; gap:8px;'>
    <div style='color: var(--muted); font-size: 0.92rem; letter-spacing: 0.08em; text-transform: uppercase;'>
      Account Risk Intelligence
    </div>
    <div style='font-size: 2.1rem; font-weight: 800; line-height: 1.1;'>
      Trust Score <span style='color: var(--cyan)'>Command Center</span>
    </div>
    <div style='color: var(--muted); margin-top: 6px; max-width: 960px; text-align: justify;'>
      A premium Trust &amp; Safety console that scans Instagram-style accounts in real time, explains exactly why each profile
      looks real or fake, surfaces coordinated campaigns, and generates audit-ready PDF reports with a single click.
    </div>
    <div style='margin-top:10px; display:flex; gap:12px; flex-wrap:wrap; justify-content:center;'>
      <div class='ts-badge'><span class='dot'></span><b>Live Demo</b><span style='color: var(--muted); margin-left: 6px'>50ms • explainable</span></div>
      <div class='ts-badge'><span class='dot safe'></span><b>Author: Charika</b></div>
      <div class='ts-badge'><span class='dot review'></span><b>Fake / Maybe Fake / Real</b></div>
    </div>
    <div style='margin-top:4px; color: var(--muted); font-size: 0.86rem;'>
      API-ready • RBAC-ready • PDF exports
    </div>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )


def page_dashboard(df: pd.DataFrame, model, importances) -> None:
    _top_banner()
    st.markdown("")
    c1, c2, c3, c4 = st.columns(4)

    # Score a sample to build KPIs
    sample = df.sample(420, random_state=1).copy()
    scored = score_dataframe(sample, model)
    sample["trust_score"] = scored["trust_score"].to_numpy()
    sample["risk"] = scored["risk_probability"].to_numpy()
    sample["tier"] = scored["risk_tier"].to_numpy()
    sample["verdict"] = scored["verdict"].to_numpy()

    blocked = int((sample["tier"] == "High Risk").sum())
    review = int((sample["tier"] == "Review").sum())
    safe = int((sample["tier"] == "Safe").sum())
    fp_demo = 2.4  # demo estimate

    with c1:
        kpi_card("Fake flagged", f"{blocked}", "vs last hour +12%", "danger")
    with c2:
        kpi_card("Maybe Fake (review)", f"{review}", "median time-to-decision 3m", "warning")
    with c3:
        kpi_card("Real passed", f"{safe}", "shadow monitoring on", "success")
    with c4:
        kpi_card("False positive rate", f"{fp_demo:.1f}%", "policy-safe thresholds", "cyan")

    st.markdown("")
    left, right = st.columns([1.35, 1.0], gap="large")

    with left:
        card("<b>Risk Trend</b><div style='color: var(--muted); margin-top: 4px;'>Campaign visibility at a glance.</div>")
        trend = sample.copy()
        trend["hour"] = trend["created_at"].dt.floor("h")
        agg = trend.groupby("hour")["risk"].mean().reset_index()
        fig = px.area(agg, x="hour", y="risk", template="plotly_dark")
        fig.update_traces(line_color=PALETTE["cyan"], fillcolor="rgba(48,213,255,0.10)")
        fig.update_layout(
            height=320,
            margin=dict(l=10, r=10, t=18, b=10),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis_title="",
            yaxis_title="Mean risk",
        )
        st.plotly_chart(fig, use_container_width=True)

    with right:
        card("<b>Campaign Spike Callouts</b><div style='color: var(--muted); margin-top: 4px;'>Auto-detected anomalies you can drill into.</div>")
        spikes = sample.sort_values("risk", ascending=False).head(6)
        rows = []
        for _, r in spikes.iterrows():
            s = score_account(r, model, importances)
            rows.append(
                {
                    "Account": r["account_id"],
                    "Handle": f"@{r['handle']}",
                    "Verdict": s.verdict,
                    "Risk": round(s.risk_probability, 2),
                    "Trust": s.trust_score,
                }
            )
        spike_df = pd.DataFrame(rows)
        st.dataframe(spike_df, use_container_width=True, hide_index=True)
        pick = st.selectbox("Open a case", options=list(spike_df["Account"]), index=0)
        if st.button("Open Case Detail"):
            st.session_state.selected_account_id = pick
            st.session_state.page = "Case Detail"


def page_scanner(df: pd.DataFrame, model, importances) -> None:
    _top_banner()
    st.markdown("")

    left, right = st.columns([1.2, 1.0], gap="large")
    with left:
        card("<b>Real-time Account Scanner</b><div style='color: var(--muted); margin-top: 4px;'>Scan one ID or batch scan for triage.</div>")
        q = st.text_input("Account ID or handle", value=str(st.session_state.selected_account_id))
        up = st.file_uploader(
            "Upload CSV (your dataset)",
            type=["csv"],
            help="CSV can include account_id, handle/username, created_at, country, plus feature columns used by the model.",
        )
        uploaded_df = None
        if up is not None:
            try:
                uploaded_df = pd.read_csv(up)
            except Exception as e:
                st.error(f"Could not read CSV: {e}")
                uploaded_df = None
        if uploaded_df is not None and not uploaded_df.empty:
            st.success(f"Loaded {len(uploaded_df):,} rows from CSV.")

        c1, c2, c3 = st.columns([1, 1, 1])
        with c1:
            batch_n = st.number_input("Batch size", min_value=10, max_value=500, value=120, step=10)
        with c2:
            mode = st.selectbox("Mode", options=["Single scan", "Batch scan"], index=0)
        with c3:
            min_tier = st.selectbox("Show", options=["All", "Maybe Fake + Fake", "Fake only"], index=0)

        if st.button("Run scan"):
            base = df
            if uploaded_df is not None and not uploaded_df.empty:
                base = uploaded_df.copy()
                # Normalize identity columns
                if "handle" not in base.columns and "username" in base.columns:
                    base["handle"] = base["username"]
                if "account_id" not in base.columns:
                    base["account_id"] = [f"CSV-{i:06d}" for i in range(len(base))]
                if "created_at" in base.columns:
                    base["created_at"] = pd.to_datetime(base["created_at"], utc=True, errors="coerce")
                else:
                    base["created_at"] = pd.Timestamp.now(tz="UTC")
                if "country" not in base.columns:
                    base["country"] = "NA"
                # Ensure all features exist
                missing = [f for f in FEATURES if f not in base.columns]
                if missing:
                    st.error(f"CSV is missing required feature columns: {', '.join(missing)}")
                    return

            if mode == "Single scan":
                handle_q = q.replace("@", "")
                target = base[base["account_id"].astype(str).eq(str(q)) | base.get("handle", pd.Series([], dtype=str)).astype(str).eq(handle_q)]
                if target.empty:
                    target = base.sample(1, random_state=5)
                target = target.iloc[0]
                s = score_account(target, model, importances)
                out = pd.DataFrame(
                    [
                        {
                            "account_id": target["account_id"],
                            "username": f"@{str(target.get('handle', target.get('username', 'user')))}",
                            "verdict": s.verdict,
                            "trust_score": s.trust_score,
                            "risk": round(s.risk_probability, 3),
                            "confidence": round(s.confidence, 2),
                            "top_reasons": ", ".join([r["name"] for r in s.reasons[:3] if r.get("name")]),
                        }
                    ]
                )
            else:
                subset = base.sample(int(batch_n), random_state=11).copy()
                scored = score_dataframe(subset, model)
                subset = subset.reset_index(drop=True)
                top_reasons = top_reasons_batch(subset, importances, k=3)
                out = pd.DataFrame(
                    {
                        "account_id": subset["account_id"].astype(str),
                        "username": "@" + subset.get("handle", subset.get("username", pd.Series(["user"] * len(subset)))).astype(str),
                        "verdict": scored["verdict"].astype(str),
                        "trust_score": scored["trust_score"].astype(int),
                        "risk": scored["risk_probability"].astype(float),
                        "confidence": scored["confidence"].astype(float),
                        "top_reasons": top_reasons,
                    }
                ).sort_values(["risk", "confidence"], ascending=False)

            if min_tier == "Maybe Fake + Fake":
                out = out[out["verdict"].isin(["Maybe Fake", "Fake"])]
            elif min_tier == "Fake only":
                out = out[out["verdict"].isin(["Fake"])]

            st.session_state.scan_results = out.reset_index(drop=True)

    with right:
        card("<b>Bulk Actions</b><div style='color: var(--muted); margin-top: 4px;'>Policy-safe enforcement with audit hooks.</div>")
        st.markdown(
            "- **Block**: high confidence, campaign-grade signals\n"
            "- **Review**: send to analyst queue + apply soft friction\n"
            "- **Allow**: keep shadow monitoring"
        )
        action = st.selectbox("Action", ["Review", "Block", "Allow"], index=0)
        rationale = st.text_area("Operator rationale (stored in audit trail)", height=90, placeholder="Short justification for the decision…")
        if st.button("Apply to selected rows"):
            st.success(f"Applied **{action}** (demo). Rationale captured.")

    st.markdown("")
    res = st.session_state.scan_results
    if res is not None and not res.empty:
        st.markdown(f"<div class='ts-card'><b>Results</b><div style='color: var(--muted); margin-top: 4px;'>Click an account to open a case.</div></div>", unsafe_allow_html=True)
        st.dataframe(res, use_container_width=True, hide_index=True)
        pick = st.selectbox("Open case from results", options=list(res["account_id"]), index=0)
        if st.button("Open selected case"):
            st.session_state.selected_account_id = pick
            st.session_state.page = "Case Detail"
    else:
        st.info("Run a scan to populate results.")


def _get_selected_row(df: pd.DataFrame) -> pd.Series:
    sel = st.session_state.selected_account_id
    hit = df[df["account_id"].eq(sel)]
    if hit.empty:
        return df.iloc[0]
    return hit.iloc[0]


def page_case_detail(df: pd.DataFrame, model, importances) -> None:
    _top_banner()
    st.markdown("")

    row = _get_selected_row(df)
    s: ScoreResult = score_account(row, model, importances)

    left, center, right = st.columns([0.9, 1.35, 1.05], gap="large")

    with left:
        created_at = pd.to_datetime(row["created_at"], utc=True)
        card(
            f"<b>Account</b>"
            f"<div style='color: var(--muted); margin-top: 6px;'>ID</div><div style='font-family: ui-monospace, SFMono-Regular, Menlo, monospace;'>{row['account_id']}</div>"
            f"<div style='color: var(--muted); margin-top: 10px;'>Username</div><div style='font-weight:700;'>@{row['handle']}</div>"
            f"<div style='color: var(--muted); margin-top: 10px;'>Verdict</div><div style='font-weight:800; color:{_risk_color(s.risk_tier)}'>{s.verdict}</div>"
            f"<div style='margin-top: 10px;'>{badge(s.risk_tier, s.confidence)}</div>"
        )
        st.plotly_chart(trust_gauge(s.trust_score, s.risk_tier), use_container_width=True)

        a1, a2, a3 = st.columns(3)
        with a1:
            st.button("Allow", use_container_width=True)
        with a2:
            st.button("Review", use_container_width=True)
        with a3:
            st.button("Block", use_container_width=True)

        st.markdown("")
        card(
            "<b>Operator shortcuts</b>"
            "<div style='color: var(--muted); margin-top: 6px;'>Ctrl+K command palette (demo spec) • 1-click audit note • webhook triggers</div>"
        )
        pdf_bytes = generate_case_pdf(
            author="Charika",
            account_id=str(row["account_id"]),
            username=str(row["handle"]),
            created_at_iso=created_at.isoformat(timespec="seconds").replace("+00:00", "Z"),
            verdict=str(s.verdict),
            trust_score=int(s.trust_score),
            risk_probability=float(s.risk_probability),
            confidence=float(s.confidence),
            details={
                "country": row.get("country", ""),
                "tz_offset_hours": row.get("tz_offset_hours", ""),
                "acct_age_days": int(row.get("acct_age_days", 0)),
            },
            reasons=s.reasons,
        )
        st.download_button(
            "Download PDF report",
            data=pdf_bytes,
            file_name=f"trustscore_report_{row['account_id']}.pdf",
            mime="application/pdf",
            use_container_width=True,
        )

    with center:
        card("<b>Evidence</b><div style='color: var(--muted); margin-top: 4px;'>Hover chips for the raw signal + reason code.</div>")
        st.markdown(evidence_chips(s.reasons), unsafe_allow_html=True)
        st.plotly_chart(waterfall_drivers(s.reasons), use_container_width=True)

        # “Receipts” panel
        age_days = int((datetime.now(tz=timezone.utc) - created_at.to_pydatetime()).total_seconds() // 86400)
        receipts = pd.DataFrame(
            [
                {"Signal": "Account age (days)", "Value": age_days},
                {"Signal": "Profile completeness", "Value": round(float(row["profile_completeness"]), 2)},
                {"Signal": "Cadence (bot-like)", "Value": round(float(row["posting_cadence_score"]), 2)},
                {"Signal": "Content duplication", "Value": round(float(row["content_duplication"]), 2)},
                {"Signal": "IP concentration", "Value": round(float(row["ip_concentration"]), 2)},
            ]
        )
        st.dataframe(receipts, use_container_width=True, hide_index=True)

    with right:
        card("<b>Timeline Replay</b><div style='color: var(--muted); margin-top: 4px;'>Scrub events like a security camera feed.</div>")
        ev = synthesize_events_for_account(row, seed=int(row["account_id"].split("-")[-1]) if "-" in row["account_id"] else 1)
        ev["label"] = np.where(ev["anomaly"], "anomaly", "normal")
        fig = px.scatter(
            ev,
            x="ts",
            y="event",
            color="label",
            template="plotly_dark",
            color_discrete_map={"normal": "rgba(147,164,199,0.65)", "anomaly": PALETTE["danger"]},
        )
        fig.update_layout(
            height=260,
            margin=dict(l=10, r=10, t=10, b=10),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis_title="",
            yaxis_title="",
            showlegend=False,
        )
        st.plotly_chart(fig, use_container_width=True)

        card("<b>Assistant</b><div style='color: var(--muted); margin-top: 4px;'>Explain • recommend • generate audit note.</div>")
        summary, detail = assistant_response(s.risk_tier, s.reasons)
        st.markdown(summary)
        st.markdown(detail)
        if st.button("Generate audit note"):
            note = audit_note(
                account_id=row["account_id"],
                handle=row["handle"],
                tier=s.risk_tier,
                trust_score=s.trust_score,
                prob_fake=s.risk_probability,
                reasons=s.reasons,
            )
            st.text_area("Audit note (copy/paste)", value=note, height=170)


def page_heatmap(df: pd.DataFrame, model, importances) -> None:
    _top_banner()
    st.markdown("")
    card("<b>Risk Heatmap</b><div style='color: var(--muted); margin-top: 4px;'>See waves before they become incidents.</div>")

    sample = df.sample(900, random_state=3).copy()
    scored = score_dataframe(sample, model)
    hx = pd.DataFrame(
        {
            "hour": pd.to_datetime(sample["created_at"], utc=True).dt.floor("h"),
            "cohort": sample["country"].astype(str),
            "risk": scored["risk_probability"].astype(float),
        }
    )
    fig = heatmap(hx, time_col="hour", value_col="risk", cohort_col="cohort")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("")
    card("<b>Drilldown</b><div style='color: var(--muted); margin-top: 4px;'>Click a cohort/time window in the full product; here’s a preview list.</div>")
    top = hx.sort_values("risk", ascending=False).head(10)
    st.dataframe(top, use_container_width=True, hide_index=True)


def page_assistant(df: pd.DataFrame, model, importances) -> None:
    _top_banner()
    st.markdown("")
    row = _get_selected_row(df)
    s: ScoreResult = score_account(row, model, importances)

    left, right = st.columns([1.15, 1.0], gap="large")
    with left:
        card("<b>Assistant Console</b><div style='color: var(--muted); margin-top: 4px;'>Operator co-pilot with an audit trail.</div>")
        prompt = st.text_area(
            "Ask about this account",
            height=110,
            placeholder="Why was this flagged? What action do you recommend? Generate an audit note…",
        )
        if st.button("Ask"):
            summary, detail = assistant_response(s.risk_tier, s.reasons)
            answer = (
                f"{summary}\n\n"
                f"{detail}\n\n"
                f"**Suggested next step:** Use soft friction for Review tier; hard block for High Risk with exportable evidence."
            )
            st.session_state.assistant_log.append(("user", prompt.strip() or "Explain this case."))
            st.session_state.assistant_log.append(("assistant", answer))

        log = st.session_state.assistant_log[-10:]
        if not log:
            st.info("Ask a question to start a replayable conversation.")
        for who, msg in log:
            if who == "user":
                card(f"<b>You</b><div style='color: var(--muted); margin-top: 6px;'>{msg}</div>")
            else:
                card(f"<b>Assistant</b><div style='color: var(--muted); margin-top: 6px;'>{msg}</div>")

    with right:
        card("<b>Context</b><div style='color: var(--muted); margin-top: 4px;'>The assistant always cites top drivers.</div>")
        st.markdown(f"**Account:** `{row['account_id']}`  •  **Handle:** `@{row['handle']}`")
        st.markdown(badge(s.risk_tier, s.confidence), unsafe_allow_html=True)
        st.plotly_chart(trust_gauge(s.trust_score, s.risk_tier), use_container_width=True)
        st.markdown(evidence_chips(s.reasons), unsafe_allow_html=True)


def page_settings() -> None:
    _top_banner()
    st.markdown("")
    left, right = st.columns([1.1, 1.0], gap="large")
    with left:
        card("<b>API Keys</b><div style='color: var(--muted); margin-top: 4px;'>Production-ready posture (demo UI).</div>")
        st.text_input("Publishable key", value="pk_live_demo_********************************", disabled=True)
        st.text_input("Secret key", value="sk_live_demo_********************************", disabled=True)
        st.markdown("**Webhooks**: `account.risk.high`, `account.review.created`, `account.decision.applied`")
        st.button("Rotate keys (demo)")

    with right:
        card("<b>RBAC</b><div style='color: var(--muted); margin-top: 4px;'>Lock down actions with roles.</div>")
        st.multiselect("Roles enabled", options=["Analyst", "Lead", "Admin", "Auditor"], default=["Analyst", "Lead"])
        st.slider("Rate limit (req/min)", min_value=100, max_value=5000, value=1000, step=100)
        st.checkbox("Shadow mode (score without enforcement)", value=True)
        st.checkbox("Require rationale for Block decisions", value=True)


def _sidebar(df: pd.DataFrame) -> str:
    with st.sidebar:
        st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
        st.markdown(
            "<div style='font-weight:800; font-size:1.05rem;'>🛡️ Trust Score</div>"
            "<div style='color: var(--muted); font-size:0.85rem;'>Fake account risk engine</div>",
            unsafe_allow_html=True,
        )
        st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

        pages = ["Dashboard", "Account Scanner", "Case Detail", "Risk Heatmap", "Assistant", "Settings & API"]
        default = pages.index(st.session_state.get("page", "Dashboard")) if st.session_state.get("page") in pages else 0
        page = st.radio("Navigation", pages, index=default)
        st.session_state.page = page

        st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)
        st.markdown("<div class='ts-card'><b>Quick open</b><div style='color: var(--muted); margin-top: 6px;'>Pick an account to jump into Case Detail.</div></div>", unsafe_allow_html=True)
        opt = st.selectbox("Account", options=list(df["account_id"].head(80)), index=0)
        if st.button("Open", use_container_width=True):
            st.session_state.selected_account_id = opt
            st.session_state.page = "Case Detail"

        st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
        st.markdown(
            "<div class='ts-card'>"
            "<b>Impact banner</b>"
            "<div style='color: var(--muted); margin-top: 6px;'>Platform Integration Ready • 50ms • 94% accuracy • 0.87 F1 (demo)</div>"
            "</div>",
            unsafe_allow_html=True,
        )

    return st.session_state.page


def main() -> None:
    df = _load_accounts()
    _ensure_state(df)
    model, importances = _model_bundle(df)

    page = _sidebar(df)

    if page == "Dashboard":
        page_dashboard(df, model, importances)
    elif page == "Account Scanner":
        page_scanner(df, model, importances)
    elif page == "Case Detail":
        page_case_detail(df, model, importances)
    elif page == "Risk Heatmap":
        page_heatmap(df, model, importances)
    elif page == "Assistant":
        page_assistant(df, model, importances)
    else:
        page_settings()


if __name__ == "__main__":
    main()

