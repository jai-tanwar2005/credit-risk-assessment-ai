"""
SQLite database layer for the Credit Risk Assessment project.
"""
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DB_PATH = str(PROJECT_ROOT / "data" / "processed" / "credit_risk.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS customers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT, age INTEGER NOT NULL, sex TEXT NOT NULL, job INTEGER NOT NULL,
    housing TEXT NOT NULL, saving_accounts TEXT NOT NULL, checking_account TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    customer_id INTEGER NOT NULL, credit_amount REAL NOT NULL, duration_months INTEGER NOT NULL,
    purpose TEXT NOT NULL, prediction TEXT NOT NULL, risk_probability REAL NOT NULL,
    decision TEXT NOT NULL, top_reasons_json TEXT NOT NULL, explanation TEXT,
    explanation_source TEXT, created_at TEXT NOT NULL,
    FOREIGN KEY (customer_id) REFERENCES customers (id)
);
CREATE INDEX IF NOT EXISTS idx_predictions_created_at ON predictions (created_at);
"""


@contextmanager
def get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db():
    with get_conn() as conn:
        conn.executescript(SCHEMA)


def save_prediction(customer: dict, result: dict, explanation: dict | None = None) -> int:
    now = datetime.now(timezone.utc).isoformat()
    with get_conn() as conn:
        cur = conn.execute(
            """INSERT INTO customers (name, age, sex, job, housing, saving_accounts, checking_account, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (customer.get("customer_name", "Unknown"), customer["age"], customer["sex"], customer["job"],
             customer["housing"], customer["saving_accounts"], customer["checking_account"], now),
        )
        customer_id = cur.lastrowid
        cur = conn.execute(
            """INSERT INTO predictions (customer_id, credit_amount, duration_months, purpose, prediction,
               risk_probability, decision, top_reasons_json, explanation, explanation_source, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (customer_id, customer["credit_amount"], customer["duration_months"], customer["purpose"],
             result["prediction"], result["risk_probability"], result["decision"],
             json.dumps(result["top_reasons"]),
             explanation.get("explanation") if explanation else None,
             explanation.get("source") if explanation else None, now),
        )
        return cur.lastrowid


def get_history(limit: int = 20) -> list[dict]:
    with get_conn() as conn:
        rows = conn.execute(
            """SELECT p.id, p.created_at, c.name AS customer_name, c.age, c.sex,
                      p.credit_amount, p.duration_months, p.purpose, p.prediction,
                      p.risk_probability, p.decision, p.top_reasons_json, p.explanation, p.explanation_source
               FROM predictions p JOIN customers c ON p.customer_id = c.id
               ORDER BY p.id DESC LIMIT ?""", (limit,),
        ).fetchall()
    records = []
    for r in rows:
        d = dict(r)
        d["top_reasons"] = json.loads(d.pop("top_reasons_json"))
        records.append(d)
    return records


def count_predictions() -> int:
    with get_conn() as conn:
        return conn.execute("SELECT COUNT(*) AS c FROM predictions").fetchone()["c"]


def clear_history():
    with get_conn() as conn:
        conn.execute("DELETE FROM predictions")
        conn.execute("DELETE FROM customers")


def summary_stats() -> dict:
    with get_conn() as conn:
        total = conn.execute("SELECT COUNT(*) AS c FROM predictions").fetchone()["c"]
        if total == 0:
            return {"total": 0, "approved": 0, "rejected": 0, "avg_risk_probability": 0.0}
        approved = conn.execute("SELECT COUNT(*) AS c FROM predictions WHERE decision='Approve'").fetchone()["c"]
        rejected = conn.execute("SELECT COUNT(*) AS c FROM predictions WHERE decision='Reject'").fetchone()["c"]
        avg_risk = conn.execute("SELECT AVG(risk_probability) AS a FROM predictions").fetchone()["a"]
        return {"total": total, "approved": approved, "rejected": rejected, "avg_risk_probability": round(avg_risk, 4)}
