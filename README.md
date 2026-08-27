# 🏦 Credit Risk Assessment — ML + Explainable AI + GenAI + RAG

An end-to-end credit risk assessment system that predicts whether a loan
applicant is likely to default, explains *why* using SHAP, turns that
explanation into natural language using GenAI, and answers loan-policy
questions using a RAG chatbot — all served through a FastAPI backend and
a Streamlit dashboard.

## What this project demonstrates

- **Machine Learning**: Random Forest & XGBoost classifiers on tabular data,
  with proper handling of class imbalance and evaluation beyond accuracy
  (Precision/Recall/F1/ROC-AUC).
- **Explainable AI (XAI)**: SHAP values explain each individual prediction,
  not just global feature importance — the "why was I rejected" answer.
- **Generative AI**: SHAP output is turned into a natural-language
  explanation via an LLM, with a rule-based fallback so the app never
  breaks if the LLM API is unavailable.
- **RAG (Retrieval-Augmented Generation)**: A FAISS vector index over loan
  policy documents powers a grounded Q&A chatbot.
- **Full-stack ML engineering**: FastAPI backend, SQLite persistence,
  Streamlit dashboard, proper train/serve feature-engineering parity.
- **Responsible AI**: `sex` is excluded from model features and used only
  for a fairness audit, since it's a protected attribute.

## Project Structure

```
credit-risk-ai/
├── data/
│   ├── raw/                  # Original datasets (Kaggle + UCI German Credit)
│   └── processed/            # Cleaned & feature-engineered CSVs, SQLite DB
├── ml/
│   ├── preprocessing/        # Data cleaning + feature engineering
│   ├── training/              # Model training script
│   ├── models/                 # Trained models (.pkl) — generate locally, see below
│   ├── explainability/          # SHAP + GenAI explanation layer
│   └── inference/                # Shared prediction logic (used by backend)
├── rag/
│   ├── documents/             # Loan policy knowledge base (source text)
│   ├── embeddings/             # Vector index builder + saved vectorizer
│   ├── vector_db/               # FAISS index + chunk metadata
│   └── chatbot/                  # RAG retrieval + answer generation
├── backend/
│   ├── main.py                 # FastAPI app (all endpoints)
│   └── db.py                     # SQLite data layer
├── frontend/
│   └── streamlit_app.py         # Dashboard (3 tabs)
├── notebooks/                  # EDA scripts
├── reports/                    # Generated charts (EDA + SHAP)
└── requirements.txt
```

## Setup

```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Mac/Linux
pip install -r requirements.txt
```

## Generate the trained models (run once)

Model files (`.pkl`, `.faiss`) aren't meant to be hand-edited or moved
between machines as binary downloads — run these five scripts once, in
order, to generate them locally:

```bash
python ml/preprocessing/load_and_clean_kaggle.py
python ml/preprocessing/feature_engineering.py
python ml/training/04_train_models.py
python ml/explainability/05_shap_explainability.py
python rag/embeddings/07_build_vector_index.py
```

## Run the app

Two terminals needed:

```bash
# Terminal 1 — backend
uvicorn backend.main:app --reload --port 8000
# Swagger docs: http://localhost:8000/docs

# Terminal 2 — dashboard
streamlit run frontend/streamlit_app.py
# Opens at http://localhost:8501
```

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Liveness check |
| POST | `/predict` | ML prediction + SHAP reasons only |
| POST | `/explain` | Full pipeline: ML + SHAP + GenAI explanation (saved to DB) |
| GET | `/history` | Past predictions from SQLite |
| GET | `/stats` | Summary: total/approved/rejected/avg risk |
| DELETE | `/history` | Clear all stored predictions |
| POST | `/chat` | RAG policy chatbot |

## Model Performance (baseline, on held-out test set)

| Metric | Random Forest | XGBoost |
|---|---|---|
| Accuracy | 72.5% | 74.5% |
| Precision | 0.53 | 0.57 |
| Recall | 0.65 | 0.65 |
| F1 | 0.59 | 0.61 |
| ROC-AUC | 0.782 | 0.739 |

Recall (65%) is the clearest area for future improvement — roughly a
third of actually-risky customers aren't being flagged yet. Next steps
would include hyperparameter tuning, threshold adjustment, or SMOTE-style
resampling.

## Using a real LLM (optional)

By default, GenAI explanations and RAG answers use a deterministic
rule-based fallback (no API key required). To use a real LLM:

```bash
export ANTHROPIC_API_KEY="sk-ant-..."     # Mac/Linux
setx ANTHROPIC_API_KEY "sk-ant-..."       # Windows
```

The code automatically detects the key and switches to LLM-generated
explanations; if the API call fails for any reason, it falls back to the
rule-based explainer so the app keeps working.

## Known limitations (honest, for interview discussion)

- **RAG embeddings**: uses TF-IDF + LSA (classical) instead of neural
  embeddings (sentence-transformers) due to a disk-space constraint in
  the development sandbox. Swappable — see comments in
  `rag/embeddings/07_build_vector_index.py`.
- **Recall is 65%**: the model still misses ~35% of risky applicants.
  Acceptable for a baseline, not yet production-grade.
- **No authentication**: API endpoints are open; a real deployment would
  need JWT auth.
- **In-memory-free but single-user**: SQLite is fine for a demo, not for
  concurrent production traffic — would need PostgreSQL at scale.

## Roadmap / Not yet built

- [ ] Fraud detection module (Isolation Forest / AutoEncoder)
- [ ] OCR for salary slip / bank statement upload
- [ ] JWT authentication
- [ ] Docker + cloud deployment
- [ ] React frontend (currently Streamlit)
- [ ] Unit tests
