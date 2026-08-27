"""
FastAPI backend for the Credit Risk Assessment project.

Run: uvicorn backend.main:app --reload --port 8000
Docs: http://localhost:8000/docs
"""
import sys
from pathlib import Path
from datetime import datetime, timezone
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from ml.inference.predict import predict_customer  # noqa: E402
from ml.explainability.genai_explainer import explain as genai_explain  # noqa: E402
from rag.chatbot.rag_chatbot import chat as rag_chat  # noqa: E402
from backend import db  # noqa: E402

app = FastAPI(title="Credit Risk Assessment API", version="0.2.0")


@app.on_event("startup")
def on_startup():
    db.init_db()


class CustomerApplication(BaseModel):
    age: int = Field(..., ge=18, le=100, example=28)
    sex: Literal["male", "female"] = Field(..., example="male")
    job: int = Field(..., ge=0, le=3, example=2)
    housing: Literal["own", "rent", "free"] = Field(..., example="own")
    saving_accounts: Literal["none", "little", "moderate", "quite rich", "rich"] = Field(..., example="little")
    checking_account: Literal["none", "little", "moderate", "rich"] = Field(..., example="moderate")
    credit_amount: float = Field(..., gt=0, example=12000)
    duration_months: int = Field(..., gt=0, example=24)
    purpose: Literal["car", "radio/TV", "furniture/equipment", "domestic appliances",
                      "repairs", "education", "business", "vacation/others"] = Field(..., example="car")
    customer_name: str | None = Field(None, example="Rahul Sharma")


class ChatQuestion(BaseModel):
    question: str = Field(..., example="What is the minimum credit score needed for a loan?")
    top_k: int = Field(3, ge=1, le=10)


@app.get("/health")
def health():
    return {"status": "ok", "time": datetime.now(timezone.utc).isoformat()}


@app.post("/predict")
def predict(application: CustomerApplication):
    try:
        return predict_customer(application.model_dump(exclude={"customer_name"}))
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/explain")
def explain_endpoint(application: CustomerApplication):
    try:
        customer_dict = application.model_dump()
        result = predict_customer({k: v for k, v in customer_dict.items() if k != "customer_name"})
        explanation = genai_explain(customer_dict, result)
        db.save_prediction(customer_dict, result, explanation)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {**result, **explanation}


@app.get("/history")
def history(limit: int = 20):
    return {"count": db.count_predictions(), "records": db.get_history(limit=limit)}


@app.get("/stats")
def stats():
    return db.summary_stats()


@app.delete("/history")
def clear_history():
    db.clear_history()
    return {"status": "cleared"}


@app.post("/chat")
def chat_endpoint(q: ChatQuestion):
    try:
        return rag_chat(q.question, top_k=q.top_k)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
