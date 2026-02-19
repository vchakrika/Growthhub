from __future__ import annotations

from datetime import datetime, timezone
from io import BytesIO
from typing import Any, Dict, Iterable

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def _safe(v: Any) -> str:
    if v is None:
        return ""
    return str(v)


def generate_case_pdf(
    *,
    author: str,
    account_id: str,
    username: str,
    created_at_iso: str,
    verdict: str,
    trust_score: int,
    risk_probability: float,
    confidence: float,
    details: Dict[str, Any],
    reasons: Iterable[Dict[str, Any]],
) -> bytes:
    """
    Generates a compact, audit-friendly PDF report for a single account case.
    Returns PDF bytes suitable for Streamlit download_button.
    """
    buf = BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=14 * mm,
        bottomMargin=14 * mm,
        title="Trust Score — Account Report",
        author=author,
    )

    # Try registering a nicer font if available (won't fail build if missing).
    try:
        pdfmetrics.registerFont(TTFont("Inter", "Inter-Regular.ttf"))
        base_font = "Inter"
    except Exception:
        base_font = "Helvetica"

    title = ParagraphStyle(name="Title", fontName=base_font, fontSize=18, leading=22, textColor=colors.HexColor("#0B1220"))
    h = ParagraphStyle(name="H", fontName=base_font, fontSize=11.5, leading=15, textColor=colors.HexColor("#0B1220"))
    b = ParagraphStyle(name="B", fontName=base_font, fontSize=10.2, leading=14, textColor=colors.HexColor("#111827"))
    muted = ParagraphStyle(name="Muted", fontName=base_font, fontSize=9.3, leading=12, textColor=colors.HexColor("#4B5563"))

    now = datetime.now(tz=timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")

    story = []
    story.append(Paragraph("Trust Score — Account Verification Report", title))
    story.append(Spacer(1, 4 * mm))
    story.append(Paragraph(f"<b>Author:</b> {author}", muted))
    story.append(Paragraph(f"<b>Generated:</b> {now}", muted))
    story.append(Spacer(1, 6 * mm))

    # Summary block
    story.append(Paragraph("Case Summary", h))
    summary_table = Table(
        [
            ["Account ID", account_id],
            ["Username", f"@{username.lstrip('@')}"],
            ["Created At", created_at_iso],
            ["Verdict", verdict],
            ["Trust Score", f"{trust_score}/100"],
            ["Risk Probability", f"{risk_probability:.2f}"],
            ["Confidence", f"{confidence:.0%}"],
        ],
        colWidths=[38 * mm, 130 * mm],
    )
    summary_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EEF2FF")),
                ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#111827")),
                ("FONT", (0, 0), (-1, -1), base_font),
                ("FONTSIZE", (0, 0), (-1, -1), 9.8),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
            ]
        )
    )
    story.append(summary_table)
    story.append(Spacer(1, 6 * mm))

    # "Why this account is Real / Fake" narrative
    rr = list(reasons)
    top_names = [r.get("name") for r in rr[:3] if r.get("name")]
    top_clause = ", ".join(top_names) if top_names else "no strong risk drivers"
    if verdict.lower() == "fake":
        why_text = (
            f"The engine marks this account as <b>Fake</b> because multiple high-risk signals align, "
            f"including: {top_clause}. Trust Score is low and the risk probability is high for this profile."
        )
    elif verdict.lower() == "maybe fake":
        why_text = (
            f"The engine marks this account as <b>Maybe Fake</b> because it shows some elevated risk signals "
            f"({top_clause}) but not enough evidence to hard-block without a human review."
        )
    else:
        why_text = (
            f"The engine marks this account as <b>Real</b> because the observed signals remain within expected "
            f"ranges and any risk indicators ({top_clause}) are weak or borderline."
        )
    story.append(Paragraph("Why this verdict?", h))
    story.append(Paragraph(why_text, b))
    story.append(Spacer(1, 5 * mm))

    # Details block
    story.append(Paragraph("Account Details", h))
    details_rows = [[k.replace("_", " ").title(), _safe(v)] for k, v in details.items()]
    if not details_rows:
        details_rows = [["(none)", ""]]
    details_table = Table(details_rows, colWidths=[55 * mm, 113 * mm])
    details_table.setStyle(
        TableStyle(
            [
                ("FONT", (0, 0), (-1, -1), base_font),
                ("FONTSIZE", (0, 0), (-1, -1), 9.6),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#E2E8F0")),
                ("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#111827")),
            ]
        )
    )
    story.append(details_table)
    story.append(Spacer(1, 6 * mm))

    # Reasons
    story.append(Paragraph("Primary Reasons (Explainable Evidence)", h))
    if not rr:
        story.append(Paragraph("No dominant drivers surfaced.", b))
    else:
        reason_rows = [["Severity", "Reason", "Evidence detail"]]
        for r in rr[:10]:
            reason_rows.append([_safe(r.get("severity")), _safe(r.get("name")), _safe(r.get("detail"))])
        rt = Table(reason_rows, colWidths=[18 * mm, 55 * mm, 95 * mm])
        rt.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#ECFDF5")),
                    ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#111827")),
                    ("FONT", (0, 0), (-1, -1), base_font),
                    ("FONTSIZE", (0, 0), (-1, -1), 9.4),
                    ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#CBD5E1")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ]
            )
        )
        story.append(rt)

    story.append(Spacer(1, 6 * mm))
    story.append(
        Paragraph(
            "Disclaimer: This report reflects a demo scoring model and available signals. Always apply platform policy and human review for borderline cases.",
            muted,
        )
    )

    doc.build(story)
    return buf.getvalue()

