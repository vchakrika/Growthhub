from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Literal

import numpy as np
import pandas as pd


RiskTier = Literal["Safe", "Review", "High Risk"]


@dataclass(frozen=True)
class Account:
    account_id: str
    handle: str
    created_at: datetime
    country: str
    tz_offset_hours: int
    profile_completeness: float  # 0..1
    avatar_reuse_score: float  # 0..1
    device_churn: float  # 0..1
    ip_concentration: float  # 0..1
    posting_cadence_score: float  # 0..1 (1 = bot-like)
    content_duplication: float  # 0..1
    outbound_inbound_ratio: float  # >=0
    follow_burst_score: float  # 0..1
    early_life_risk: float  # 0..1


def _rng(seed: int = 7) -> np.random.Generator:
    return np.random.default_rng(seed)


def generate_accounts(n: int = 2500, seed: int = 7) -> pd.DataFrame:
    r = _rng(seed)
    now = datetime.now(tz=timezone.utc)

    countries = ["US", "GB", "IN", "NG", "BR", "DE", "FR", "JP", "PH", "MX"]
    tz_offsets = {"US": -5, "GB": 0, "IN": 5, "NG": 1, "BR": -3, "DE": 1, "FR": 1, "JP": 9, "PH": 8, "MX": -6}

    # Base population
    country = r.choice(countries, size=n, p=[0.20, 0.08, 0.18, 0.06, 0.10, 0.07, 0.07, 0.06, 0.10, 0.08])
    tz = np.array([tz_offsets[c] for c in country])

    acct_age_days = r.exponential(scale=220, size=n).clip(0, 1500)
    created_at = np.array([now - timedelta(days=float(d)) for d in acct_age_days])

    profile_completeness = r.beta(4, 2, size=n)
    avatar_reuse_score = r.beta(1.8, 6.5, size=n)
    device_churn = r.beta(2, 7, size=n)
    ip_concentration = r.beta(2.2, 6.3, size=n)
    posting_cadence_score = r.beta(2.0, 5.8, size=n)
    content_duplication = r.beta(1.6, 6.0, size=n)
    outbound_inbound_ratio = r.lognormal(mean=0.25, sigma=0.7, size=n)
    follow_burst_score = r.beta(2.0, 6.0, size=n)
    early_life_risk = r.beta(2.0, 6.5, size=n)

    # Inject coordinated “fake waves”
    wave = r.random(n) < 0.18
    profile_completeness[wave] = r.beta(1.5, 5.5, size=wave.sum())
    posting_cadence_score[wave] = r.beta(4.8, 1.8, size=wave.sum())
    content_duplication[wave] = r.beta(4.2, 2.0, size=wave.sum())
    device_churn[wave] = r.beta(4.0, 2.2, size=wave.sum())
    ip_concentration[wave] = r.beta(4.0, 2.3, size=wave.sum())
    follow_burst_score[wave] = r.beta(4.0, 2.2, size=wave.sum())
    early_life_risk[wave] = r.beta(4.5, 1.9, size=wave.sum())
    outbound_inbound_ratio[wave] = r.lognormal(mean=1.0, sigma=0.55, size=wave.sum())
    acct_age_days[wave] = r.exponential(scale=12, size=wave.sum()).clip(0, 40)
    created_at[wave] = np.array([now - timedelta(days=float(d)) for d in acct_age_days[wave]])

    # Instagram-style usernames: lowercase, digits, underscore/dot, short + memorable.
    stems = np.array(
        [
            "nova",
            "luna",
            "arya",
            "zayn",
            "kiara",
            "mira",
            "ravi",
            "noor",
            "jay",
            "sam",
            "ria",
            "kiran",
            "nina",
            "alex",
            "riah",
            "vani",
            "mohit",
            "tanya",
            "arjun",
            "isha",
            "rohan",
            "diya",
            "veer",
            "tara",
            "neel",
        ]
    )
    suffix = r.integers(0, 9999, size=n)
    sep = r.choice(["", "", "", "_", ".", "__"], size=n, p=[0.40, 0.20, 0.10, 0.14, 0.10, 0.06])
    stem1 = r.choice(stems, size=n)
    stem2 = r.choice(stems, size=n)
    two_part = r.random(n) < 0.33
    base = np.where(two_part, stem1 + sep + stem2, stem1)
    add_digits = r.random(n) < 0.62
    handle = np.where(add_digits, base + sep + np.char.zfill(suffix.astype(str), 2), base)
    handle = np.char.lower(handle.astype(str))
    # Ensure uniqueness with a tiny salt if collisions occur.
    handle = pd.Series(handle).astype(str)
    if handle.duplicated().any():
        salt = r.integers(0, 99, size=n).astype(str)
        handle = handle + "_" + salt
    handle = handle.to_numpy()
    account_id = np.array([f"ACCT-{r.integers(10_000_000, 99_999_999):d}" for _ in range(n)])

    df = pd.DataFrame(
        {
            "account_id": account_id,
            "handle": handle,
            "created_at": created_at,
            "country": country,
            "tz_offset_hours": tz,
            "acct_age_days": acct_age_days,
            "profile_completeness": profile_completeness,
            "avatar_reuse_score": avatar_reuse_score,
            "device_churn": device_churn,
            "ip_concentration": ip_concentration,
            "posting_cadence_score": posting_cadence_score,
            "content_duplication": content_duplication,
            "outbound_inbound_ratio": outbound_inbound_ratio,
            "follow_burst_score": follow_burst_score,
            "early_life_risk": early_life_risk,
        }
    )

    return df


def synthesize_events_for_account(account_row: pd.Series, seed: int = 0) -> pd.DataFrame:
    r = _rng(int(seed) % 10_000 + 13)
    created_at: datetime = account_row["created_at"]
    now = datetime.now(tz=timezone.utc)
    horizon_minutes = int(min(24 * 60, max(30, (now - created_at).total_seconds() // 60)))

    n_events = int(r.integers(18, 45))
    minutes = np.sort(r.integers(0, horizon_minutes, size=n_events))

    base_types = ["login", "view", "post", "follow", "dm", "report"]
    weights = np.array([0.14, 0.34, 0.16, 0.16, 0.14, 0.06])

    bot_like = float(account_row["posting_cadence_score"]) > 0.72 or float(account_row["content_duplication"]) > 0.72
    if bot_like:
        weights = np.array([0.10, 0.22, 0.26, 0.22, 0.16, 0.04])

    types = r.choice(base_types, size=n_events, p=weights / weights.sum())

    ts = [created_at + timedelta(minutes=int(m)) for m in minutes]
    ev = pd.DataFrame({"ts": ts, "event": types})
    ev["ts"] = pd.to_datetime(ev["ts"], utc=True)

    # “Anomaly” hints for timeline replay UI
    ev["anomaly"] = False
    if float(account_row["follow_burst_score"]) > 0.75:
        pick = r.choice(ev.index, size=max(1, n_events // 8), replace=False)
        ev.loc[pick, "anomaly"] = True
        ev.loc[pick, "event"] = "follow_burst"
    if float(account_row["ip_concentration"]) > 0.78:
        pick = r.choice(ev.index, size=max(1, n_events // 10), replace=False)
        ev.loc[pick, "anomaly"] = True
        ev.loc[pick, "event"] = "ip_cluster"

    return ev.sort_values("ts")

