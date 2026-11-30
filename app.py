import os
import time
from collections import deque
from typing import Dict, List, Optional
import joblib
import pandas as pd
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel
from features import extract_session_features

app = FastAPI(title="Smart Dryer IBJ Cloud ML Inference")
API_KEY = os.getenv("API_KEY", "ibj-dryer-secret-2026")

ARTIFACT = joblib.load("smart_dryer_model.joblib")
MODEL = ARTIFACT["model"]
FEATURES = ARTIFACT["features"]

SESSION_BUFFERS: Dict[str, deque] = {}
PROB_HISTORY: Dict[str, List[float]] = {}
LAST_SEEN: Dict[str, float] = {}

class TelemetryPayload(BaseModel):
    session_id: str
    t: float
    heat: Optional[float] = None
    out: Optional[float] = None
    in_temp: Optional[float] = None
    rh_out: Optional[float] = None
    rh_in: Optional[float] = None
    w_out: Optional[float] = None
    w_in: Optional[float] = None
    fan: int = 1
    heater: int = 1

def _cleanup_stale_sessions(ttl_sec: int = 7200):
    now = time.time()
    stale_ids = [sid for sid, ts in LAST_SEEN.items() if now - ts > ttl_sec]
    for sid in stale_ids:
        SESSION_BUFFERS.pop(sid, None)
        PROB_HISTORY.pop(sid, None)
        LAST_SEEN.pop(sid, None)

@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "model": ARTIFACT["model_name"],
        "active_sessions": len(SESSION_BUFFERS),
    }

@app.post("/predict")
def predict_dryness(
    payload: TelemetryPayload,
    x_api_key: Optional[str] = Header(default=None),
):
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API Key")

    _cleanup_stale_sessions()
    sid = payload.session_id
    LAST_SEEN[sid] = time.time()

    is_new = sid not in SESSION_BUFFERS
    is_restarted = (
        not is_new
        and len(SESSION_BUFFERS[sid]) > 0
        and payload.t < SESSION_BUFFERS[sid][-1]["t"]
    )
    if is_new or is_restarted:
        SESSION_BUFFERS[sid] = deque(maxlen=1500)
        PROB_HISTORY[sid] = []

    row = {"t": payload.t, "fan": payload.fan, "heater": payload.heater}
    for attr, col in [
        ("heat", "heat"),
        ("out", "out"),
        ("in_temp", "in"),
        ("rh_out", "rh_out"),
        ("rh_in", "rh_in"),
        ("w_out", "w_out"),
        ("w_in", "w_in"),
    ]:
        val = getattr(payload, attr)
        if val is not None:
            row[col] = val

    SESSION_BUFFERS[sid].append(row)

    df_hist = pd.DataFrame(list(SESSION_BUFFERS[sid]))
    df_feat = extract_session_features(df_hist)
    latest_row = df_feat.iloc[[-1]][FEATURES]

    raw_prob = float(MODEL.predict_proba(latest_row)[0, 1])
    PROB_HISTORY[sid].append(raw_prob)

    prob_ema = float(
        pd.Series(PROB_HISTORY[sid]).ewm(span=ARTIFACT["ema_span"], adjust=False).mean().iloc[-1]
    )
    auto_stop = bool(
        payload.t >= ARTIFACT["min_safe_time_sec"] and prob_ema >= ARTIFACT["prob_threshold"]
    )

    return {
        "session_id": sid,
        "t": payload.t,
        "raw_prob": round(raw_prob, 4),
        "prob_ema": round(prob_ema, 4),
        "auto_stop": auto_stop,
    }