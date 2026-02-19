from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

RiskTier = Literal["Safe", "Review", "High Risk"]
Verdict = Literal["Real", "Maybe Fake", "Fake"]


FEATURES: List[str] = [
    "acct_age_days",
    "profile_completeness",
    "avatar_reuse_score",
    "device_churn",
    "ip_concentration",
    "posting_cadence_score",
    "content_duplication",
    "outbound_inbound_ratio",
    "follow_burst_score",
    "early_life_risk",
]

FEATURE_LABELS: Dict[str, str] = {
    "acct_age_days": "New account burst window",
    "profile_completeness": "Low profile completeness",
    "avatar_reuse_score": "Avatar reuse signal",
    "device_churn": "Device/session churn",
    "ip_concentration": "Shared infrastructure cluster",
    "posting_cadence_score": "Automation-like cadence",
    "content_duplication": "Near-duplicate content",
    "outbound_inbound_ratio": "Spammy outbound ratio",
    "follow_burst_score": "Follow burst behavior",
    "early_life_risk": "Early-life risk signature",
}


@dataclass(frozen=True)
class ScoreResult:
    trust_score: int  # 0..100
    risk_probability: float  # 0..1 (fake likelihood)
    risk_tier: RiskTier
    verdict: Verdict
    confidence: float  # 0..1
    reasons: List[Dict[str, Any]]  # {name, severity, detail, contribution}


def _make_label(df: pd.DataFrame) -> pd.Series:
    # Demo label: mixture of “obvious” bot signals + early-life risk.
    z = (
        1.25 * (1 - df["profile_completeness"])
        + 1.35 * df["posting_cadence_score"]
        + 1.10 * df["content_duplication"]
        + 0.95 * df["ip_concentration"]
        + 0.85 * df["device_churn"]
        + 0.65 * df["follow_burst_score"]
        + 0.55 * df["early_life_risk"]
        + 0.35 * np.tanh(np.log1p(df["outbound_inbound_ratio"]))
        + 0.20 * (df["acct_age_days"] < 14).astype(float)
    )
    noise = np.random.default_rng(42).normal(0, 0.15, size=len(df))
    p = 1 / (1 + np.exp(-(z + noise - 2.2)))
    return (p > 0.5).astype(int)


def train_demo_model(df: pd.DataFrame) -> Tuple[RandomForestClassifier, Dict[str, float]]:
    X = df[FEATURES].copy()
    y = _make_label(df)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.22, random_state=21, stratify=y)

    clf = RandomForestClassifier(
        n_estimators=280,
        random_state=21,
        max_depth=10,
        min_samples_leaf=3,
        n_jobs=-1,
        class_weight="balanced_subsample",
    )
    clf.fit(X_train, y_train)

    # Lightweight “confidence” proxy: feature importances normalized
    importances = {f: float(w) for f, w in zip(FEATURES, clf.feature_importances_)}
    return clf, importances


def _tier(prob_fake: float) -> RiskTier:
    if prob_fake >= 0.75:
        return "High Risk"
    if prob_fake >= 0.45:
        return "Review"
    return "Safe"

def tier_to_verdict(tier: RiskTier) -> Verdict:
    if tier == "High Risk":
        return "Fake"
    if tier == "Review":
        return "Maybe Fake"
    return "Real"


def _trust_score(prob_fake: float) -> int:
    # Map fake-likelihood to trust score (higher is better).
    score = int(round(100 * (1 - prob_fake)))
    return int(np.clip(score, 0, 100))


def _confidence(prob_fake: float) -> float:
    # Confidence higher away from boundary.
    return float(np.clip(0.55 + abs(prob_fake - 0.5) * 0.9, 0.0, 0.98))

def _normalize_feature_values(frame: pd.DataFrame) -> pd.DataFrame:
    x = frame.copy()
    x["acct_age_days"] = 1 / (1 + x["acct_age_days"].astype(float) / 30)
    x["profile_completeness"] = 1 - x["profile_completeness"].astype(float)
    x["outbound_inbound_ratio"] = np.tanh(np.log1p(x["outbound_inbound_ratio"].astype(float)))
    # The rest are already 0..1 in our synthetic data and typical platform-normalized features
    for col in [
        "avatar_reuse_score",
        "device_churn",
        "ip_concentration",
        "posting_cadence_score",
        "content_duplication",
        "follow_burst_score",
        "early_life_risk",
    ]:
        x[col] = x[col].astype(float)
    return x[FEATURES]


def score_dataframe(df: pd.DataFrame, model: RandomForestClassifier) -> pd.DataFrame:
    X = df[FEATURES].astype(float)
    prob = model.predict_proba(X)[:, 1].astype(float)
    trust = np.clip(np.round(100 * (1 - prob)).astype(int), 0, 100)
    tier = np.where(prob >= 0.75, "High Risk", np.where(prob >= 0.45, "Review", "Safe")).astype(object)
    conf = np.clip(0.55 + np.abs(prob - 0.5) * 0.9, 0.0, 0.98).astype(float)
    out = pd.DataFrame({"risk_probability": prob, "trust_score": trust, "risk_tier": tier, "confidence": conf})
    out["verdict"] = out["risk_tier"].map({"Safe": "Real", "Review": "Maybe Fake", "High Risk": "Fake"}).astype(object)
    return out


def top_reasons_batch(
    df: pd.DataFrame,
    feature_importances: Dict[str, float],
    k: int = 3,
) -> List[str]:
    Xn = _normalize_feature_values(df[FEATURES])
    w = np.array([feature_importances.get(f, 0.0) for f in FEATURES], dtype=float)
    contrib = Xn.to_numpy(dtype=float) * w[None, :]
    denom = contrib.sum(axis=1, keepdims=True)
    denom[denom == 0] = 1.0
    contrib = contrib / denom
    top_idx = np.argsort(contrib, axis=1)[:, ::-1][:, :k]
    labels = [FEATURE_LABELS[f] for f in FEATURES]
    out = []
    for i in range(contrib.shape[0]):
        out.append(", ".join(labels[j] for j in top_idx[i]))
    return out


def explain_case(
    row: pd.Series,
    prob_fake: float,
    feature_importances: Dict[str, float],
) -> List[Dict[str, Any]]:
    # “Waterfall-style” contributions for UI: feature_value * importance in a normalized space.
    # Not SHAP, but stable for demo and visually intuitive.
    vals = row[FEATURES].astype(float).to_dict()

    # Normalize some features so contributions feel comparable.
    norm = {
        "acct_age_days": 1 / (1 + vals["acct_age_days"] / 30),
        "profile_completeness": 1 - vals["profile_completeness"],
        "avatar_reuse_score": vals["avatar_reuse_score"],
        "device_churn": vals["device_churn"],
        "ip_concentration": vals["ip_concentration"],
        "posting_cadence_score": vals["posting_cadence_score"],
        "content_duplication": vals["content_duplication"],
        "outbound_inbound_ratio": float(np.tanh(np.log1p(vals["outbound_inbound_ratio"]))),
        "follow_burst_score": vals["follow_burst_score"],
        "early_life_risk": vals["early_life_risk"],
    }

    contrib = {k: norm[k] * feature_importances.get(k, 0.0) for k in FEATURES}
    scale = sum(contrib.values()) or 1.0
    contrib = {k: float(v / scale) for k, v in contrib.items()}

    def sev(x: float) -> int:
        if x >= 0.16:
            return 3
        if x >= 0.10:
            return 2
        return 1

    reasons = []
    for f, w in sorted(contrib.items(), key=lambda kv: kv[1], reverse=True)[:7]:
        reasons.append(
            {
                "name": FEATURE_LABELS[f],
                "severity": sev(w),
                "detail": f"{f}={vals[f]:.3g} • contribution={w:.2f}",
                "contribution": w,
            }
        )

    if prob_fake >= 0.75:
        reasons.insert(
            0,
            {
                "name": "Campaign-grade risk pattern",
                "severity": 3,
                "detail": "Multiple high-signal indicators align; treat as coordinated inauthentic behavior until cleared.",
                "contribution": 0.0,
            },
        )
    return reasons


def score_account(
    row: pd.Series,
    model: RandomForestClassifier,
    feature_importances: Dict[str, float],
) -> ScoreResult:
    X = row[FEATURES].astype(float).to_frame().T
    prob_fake = float(model.predict_proba(X)[0, 1])
    tier = _tier(prob_fake)
    verdict = tier_to_verdict(tier)
    trust = _trust_score(prob_fake)
    conf = _confidence(prob_fake)
    reasons = explain_case(row=row, prob_fake=prob_fake, feature_importances=feature_importances)
    return ScoreResult(
        trust_score=trust,
        risk_probability=prob_fake,
        risk_tier=tier,
        verdict=verdict,
        confidence=conf,
        reasons=reasons,
    )

