from __future__ import annotations

from functools import lru_cache
from typing import Any, Dict

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from trustscore.data import generate_accounts
from trustscore.scoring import FEATURES, score_account, train_demo_model


app = FastAPI(title="Trust Score API", version="0.1.0")


class ScoreRequest(BaseModel):
    features: Dict[str, float] = Field(
        ...,
        description=f"Feature map with keys: {', '.join(FEATURES)}",
        examples=[
            {
                "acct_age_days": 3,
                "profile_completeness": 0.2,
                "avatar_reuse_score": 0.7,
                "device_churn": 0.6,
                "ip_concentration": 0.8,
                "posting_cadence_score": 0.9,
                "content_duplication": 0.85,
                "outbound_inbound_ratio": 6.2,
                "follow_burst_score": 0.7,
                "early_life_risk": 0.8,
            }
        ],
    )


class ScoreResponse(BaseModel):
    trust_score: int
    risk_probability: float
    risk_tier: str
    confidence: float
    reasons: list[dict[str, Any]]


@lru_cache(maxsize=1)
def _bundle():
    df = generate_accounts(n=2500, seed=7)
    model, importances = train_demo_model(df)
    return model, importances


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/score", response_model=ScoreResponse)
def score(req: ScoreRequest) -> ScoreResponse:
    model, importances = _bundle()
    row = pd.Series({k: float(req.features.get(k, 0.0)) for k in FEATURES})
    s = score_account(row, model, importances)
    return ScoreResponse(
        trust_score=s.trust_score,
        risk_probability=s.risk_probability,
        risk_tier=s.risk_tier,
        confidence=s.confidence,
        reasons=s.reasons,
    )

