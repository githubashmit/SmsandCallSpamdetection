from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np
import uvicorn

# ------------------ Load models ------------------
call_model = joblib.load("call_spam_model.pkl")
sms_model = joblib.load("sms_spam_model.pkl")  # text model (e.g., pipeline with Tfidf + classifier)

# ------------------ Input Schemas ------------------
class CallFeatures(BaseModel):
    calls_last_24h: int
    calls_last_7d: int
    avg_duration_seconds: float
    ratio_missed_calls: float
    is_in_contacts: int

class SMSFeatures(BaseModel):
    text: str

# ------------------ FastAPI Init ------------------
app = FastAPI(title="Spam Detection API", version="1.0")

# ------------------ Home ------------------
@app.get("/")
def home():
    return {"message": "🚀 Spam Detection API running!"}

# ------------------ Call Spam Prediction ------------------
@app.post("/predict_call")
def predict_call(features: CallFeatures):
    data = np.array([[features.calls_last_24h,
                      features.calls_last_7d,
                      features.avg_duration_seconds,
                      features.ratio_missed_calls,
                      features.is_in_contacts]])
    prediction = call_model.predict(data)[0]
    proba = call_model.predict_proba(data)[0]

    return {
        "prediction": "SPAM" if prediction == 1 else "NOT SPAM",
        "probability": {
            "NOT SPAM": round(float(proba[0]), 3),
            "SPAM": round(float(proba[1]), 3)
        }
    }

# ------------------ SMS Spam Prediction ------------------
@app.post("/predict_sms")
def predict_sms(features: SMSFeatures):
    prob = sms_model.predict_proba([features.text])[0][1]
    return {
        "spam_prob": round(float(prob), 3),
        "label": "spam" if prob > 0.5 else "ham"
    }

if __name__ == "__main__":
    uvicorn.run("main:app",host="0.0.0.0",port=10000)
