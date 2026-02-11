import os
import joblib
import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
from catboost import CatBoostClassifier
import uvicorn

app = FastAPI()

model = None
label_encoder = None


# --- Pydantic Models ---
class Item(BaseModel):
    name: str
    price: float


class Transaction(BaseModel):
    transaction_id: str
    terminal_name: Optional[str] = "unknown"
    terminal_description: Optional[str] = "unknown"
    city: Optional[str] = "unknown"
    amount: float
    items: List[Item] = []


class BatchTransaction(BaseModel):
    transactions: List[Transaction]


# --- Startup & Health ---
@app.on_event("startup")
def load_model():
    global model, label_encoder
    model_path = "model/catboost_model.cbm"
    le_path = "model/label_encoder.pkl"

    if os.path.exists(model_path) and os.path.exists(le_path):
        model = CatBoostClassifier()
        model.load_model(model_path)
        label_encoder = joblib.load(le_path)
        print("✅ Model loaded successfully")
    else:
        print("⚠️ Model files not found! /predict will fail.")


@app.get("/health")
def health():
    if model is None:
        raise HTTPException(status_code=503, detail="Model not ready")
    return {"status": "ok"}


@app.get("/model/info")
def model_info():
    return {"model_name": "mcc-classifier", "model_version": "1.0.0"}


# --- Logic ---
def preprocess_batch(transactions: List[Transaction]) -> pd.DataFrame:
    rows = []
    for tx in transactions:
        # 1. Текстовые поля (обработка None -> "unknown")
        t_name = str(tx.terminal_name) if tx.terminal_name else "unknown"
        t_desc = str(tx.terminal_description) if tx.terminal_description else "unknown"
        city = str(tx.city) if tx.city else "unknown"

        # 2. Агрегация товаров
        if tx.items:
            names = [i.name for i in tx.items]
            prices = [i.price for i in tx.items]

            items_str = " ".join(names)
            p_mean = np.mean(prices)
            p_sum = np.sum(prices)
            p_count = len(prices)
        else:
            # Если товаров нет
            items_str = "unknown"
            p_mean = 0.0
            p_sum = 0.0
            p_count = 0

        # 3. Формирование full_text (Строго как в train.py!)
        # Порядок: name + desc + city + items
        full_text = f"{t_name} {t_desc} {city} {items_str}"

        # 4. Сборка строки. Колонки должны совпадать с X в train.py
        rows.append({
            "amount": tx.amount,
            "full_text": full_text,
            "item_price_mean": p_mean,
            "item_price_sum": p_sum,
            "item_price_count": p_count
        })

    return pd.DataFrame(rows)


# --- Endpoints ---
@app.post("/predict")
def predict(tx: Transaction):
    if not model:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        # Превращаем в DataFrame
        df = preprocess_batch([tx])

        # Инференс
        probs = model.predict_proba(df)[0]
        top_idx = np.argmax(probs)
        pred_mcc = label_encoder.inverse_transform([top_idx])[0]
        confidence = probs[top_idx]

        return {
            "transaction_id": tx.transaction_id,
            "predicted_mcc": int(pred_mcc),
            "confidence": float(confidence)
        }
    except Exception as e:
        # Ловим любые ошибки данных, чтобы вернуть 400, а не 500
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/predict/batch")
def predict_batch(payload: BatchTransaction):
    if not model:
        raise HTTPException(status_code=503, detail="Model not loaded")

    if not payload.transactions:
        return {"predictions": []}

    try:
        df = preprocess_batch(payload.transactions)

        # Векторное предсказание (быстро)
        probs = model.predict_proba(df)
        top_idxs = np.argmax(probs, axis=1)
        confs = np.max(probs, axis=1)
        mccs = label_encoder.inverse_transform(top_idxs)

        results = []
        for i, tx in enumerate(payload.transactions):
            results.append({
                "transaction_id": tx.transaction_id,
                "predicted_mcc": int(mccs[i]),
                "confidence": float(confs[i])
            })

        return {"predictions": results}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8080)
