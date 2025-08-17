# main.py — FastAPI backend (robust loader + safe predict_proba)

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional, Tuple, Any
import pandas as pd
import numpy as np
import joblib, pickle, os, time, logging

# ---------- Logging ----------
logger = logging.getLogger("credit-api")
logging.basicConfig(level=logging.INFO)

# ---------- Config ----------
MODEL_PATH = "lightgbm_model.pkl"   # แก้ได้
MODEL_VERSION = "lgbm_v1"

# ค่ามาตรฐาน (จะถูก override ถ้าไฟล์โมเดลมี feature_order)
FEATURE_ORDER = [
    "LIMIT_BAL","SEX","EDUCATION","MARRIAGE","AGE",
    "PAY_0","PAY_2","PAY_3","PAY_4","PAY_5","PAY_6",
    "BILL_AMT1","BILL_AMT2","BILL_AMT3","BILL_AMT4","BILL_AMT5","BILL_AMT6",
    "PAY_AMT1","PAY_AMT2","PAY_AMT3","PAY_AMT4","PAY_AMT5","PAY_AMT6",
    "AVG_BILL_AMT","CREDIT_UTILIZATION","AVG_PAY_AMT","PAYMENT_RATIO","LATE_PAYMENT_COUNT"
]

# ---------- Schemas ----------
class Features(BaseModel):
    LIMIT_BAL: float
    SEX: int = Field(..., description="1=male, 2=female")
    EDUCATION: int
    MARRIAGE: int
    AGE: int
    PAY_0: int = Field(..., ge=-2, le=8)
    PAY_2: int = Field(..., ge=-2, le=8)
    PAY_3: int = Field(..., ge=-2, le=8)
    PAY_4: int = Field(..., ge=-2, le=8)
    PAY_5: int = Field(..., ge=-2, le=8)
    PAY_6: int = Field(..., ge=-2, le=8)
    BILL_AMT1: float
    BILL_AMT2: float
    BILL_AMT3: float
    BILL_AMT4: float
    BILL_AMT5: float
    BILL_AMT6: float
    PAY_AMT1: float
    PAY_AMT2: float
    PAY_AMT3: float
    PAY_AMT4: float
    PAY_AMT5: float
    PAY_AMT6: float

class Prediction(BaseModel):
    prob_default: float
    label: int
    threshold: float
    model_version: str
    ts: float

# ---------- App ----------
app = FastAPI(title="Credit Default API", version="1.1.0")

ALLOWED = [
    "http://localhost:8501", "http://127.0.0.1:8501",
    "http://localhost:5173", "http://127.0.0.1:5173",
    "http://localhost:3000", "http://127.0.0.1:3000",
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------- Model Loading ----------
model: Any = None
loaded_feature_order: Optional[list] = None

def _joblib_or_pickle_load(path: str):
    """ลองโหลดด้วย joblib ก่อน ถ้าไม่ได้ค่อยใช้ pickle"""
    try:
        return joblib.load(path)
    except Exception as e1:
        with open(path, "rb") as f:
            return pickle.load(f)

def load_any_model(path: str) -> Tuple[Any, Optional[list]]:
    obj = _joblib_or_pickle_load(path)
    feat = None
    mdl = obj
    if isinstance(obj, dict):
        # รองรับโครงยอดฮิต
        if "model" in obj: mdl = obj["model"]
        elif "pipeline" in obj: mdl = obj["pipeline"]
        feat = obj.get("feature_order") or obj.get("FEATURE_ORDER")
    return mdl, feat

def safe_predict_proba(mdl: Any, X: pd.DataFrame) -> np.ndarray:
    # 1) predict_proba (ดีที่สุด)
    if hasattr(mdl, "predict_proba"):
        p = mdl.predict_proba(X)
        p = np.asarray(p)
        if p.ndim == 2 and p.shape[1] >= 2:
            return p[:, 1]
        # บางคลาสให้เวกเตอร์เดียว
        return p.reshape(-1)
    # 2) decision_function (เช่น SVM) → แปลงเป็น prob แบบ logistic
    if hasattr(mdl, "decision_function"):
        z = mdl.decision_function(X)
        z = np.asarray(z).reshape(-1)
        return 1.0 / (1.0 + np.exp(-z))
    # 3) เหลือเชื่อมมาก: ใช้ predict แล้วแปลงเป็น float (จะได้ 0/1)
    if hasattr(mdl, "predict"):
        y = mdl.predict(X)
        return np.asarray(y, dtype=float).reshape(-1)
    raise RuntimeError("Model has no predict_proba / decision_function / predict")

@app.on_event("startup")
def _startup():
    global model, loaded_feature_order, FEATURE_ORDER
    if not os.path.exists(MODEL_PATH):
        logger.error("Model file not found at %s", MODEL_PATH)
        model = None
        return
    try:
        model, loaded_feature_order = load_any_model(MODEL_PATH)
        if loaded_feature_order:
            FEATURE_ORDER = list(loaded_feature_order)
        logger.info("Loaded model type: %s", type(model))
        logger.info("Using feature order: %s", FEATURE_ORDER)
    except Exception as e:
        logger.exception("Failed to load model: %s", e)
        model = None

@app.get("/health")
def health():
    return {
        "status": "ok" if model is not None else "model_missing",
        "model_version": MODEL_VERSION,
        "model_type": str(type(model)) if model is not None else None,
        "feature_count": len(FEATURE_ORDER) if FEATURE_ORDER else 0,
        "time": time.time(),
    }

def _engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add engineered features to the dataframe"""
    df = df.copy()
    # Average bill amount
    bill_cols = ['BILL_AMT1', 'BILL_AMT2', 'BILL_AMT3', 'BILL_AMT4', 'BILL_AMT5', 'BILL_AMT6']
    df['AVG_BILL_AMT'] = df[bill_cols].mean(axis=1)
    
    # Credit utilization
    df['CREDIT_UTILIZATION'] = df['AVG_BILL_AMT'] / df['LIMIT_BAL']
    df['CREDIT_UTILIZATION'] = df['CREDIT_UTILIZATION'].fillna(0)
    
    # Average payment amount
    pay_cols = ['PAY_AMT1', 'PAY_AMT2', 'PAY_AMT3', 'PAY_AMT4', 'PAY_AMT5', 'PAY_AMT6']
    df['AVG_PAY_AMT'] = df[pay_cols].mean(axis=1)
    
    # Payment ratio
    df['PAYMENT_RATIO'] = df['AVG_PAY_AMT'] / df['AVG_BILL_AMT']
    df['PAYMENT_RATIO'] = df['PAYMENT_RATIO'].fillna(0)
    df['PAYMENT_RATIO'] = np.where(np.isinf(df['PAYMENT_RATIO']), 0, df['PAYMENT_RATIO'])
    
    # Late payment count
    pay_status_cols = ['PAY_0', 'PAY_2', 'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6']
    df['LATE_PAYMENT_COUNT'] = (df[pay_status_cols] > 0).sum(axis=1)
    
    return df

def _ensure_feature_order(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in FEATURE_ORDER if c not in df.columns]
    if missing:
        raise HTTPException(status_code=400, detail=f"Missing features: {missing}")
    return df[FEATURE_ORDER]

@app.post("/predict", response_model=Prediction)
def predict(item: Features, threshold: float = 0.5):
    if model is None:
        raise HTTPException(status_code=503, detail=f"Model not found at {MODEL_PATH}")
    try:
        df = pd.DataFrame([item.model_dump()])
        df = _engineer_features(df)  # Add engineered features
        df = _ensure_feature_order(df)
        proba = float(safe_predict_proba(model, df)[0])
        # sanity clip
        proba = float(np.clip(proba, 0.0, 1.0))
        label = int(proba >= threshold)
        # Return both old and new format for compatibility
        return {
            "prob_default": proba,
            "risk_probability": proba,  # New format
            "label": label,
            "risk_score": label,  # New format
            "threshold": threshold,
            "model_version": MODEL_VERSION,
            "ts": time.time(),
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Inference failed: %s", e)
        # ส่งรายละเอียดบางส่วนให้ดีบัก (dev เท่านั้น)
        raise HTTPException(status_code=500, detail=f"Inference error: {type(e).__name__}: {e}")

@app.post("/predict_batch", response_model=List[Prediction])
def predict_batch(items: List[Features], threshold: float = 0.5):
    if model is None:
        raise HTTPException(status_code=503, detail=f"Model not found at {MODEL_PATH}")
    try:
        df = pd.DataFrame([it.model_dump() for it in items])
        df = _ensure_feature_order(df)
        probas = safe_predict_proba(model, df)
        out = []
        ts = time.time()
        for p in probas:
            p = float(np.clip(float(p), 0.0, 1.0))
            out.append({
                "prob_default": p,
                "label": int(p >= threshold),
                "threshold": threshold,
                "model_version": MODEL_VERSION,
                "ts": ts,
            })
        return out
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Batch inference failed: %s", e)
        raise HTTPException(status_code=500, detail=f"Inference error: {type(e).__name__}: {e}")
