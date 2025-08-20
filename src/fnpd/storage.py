import os
import json
import sqlite3
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "..", "data", "user_data.db")
DB_PATH = os.path.abspath(DB_PATH)


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS analyses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    text TEXT NOT NULL,
    labels_json TEXT NOT NULL,
    evidence_json TEXT NOT NULL,
    cues_json TEXT NOT NULL,
    model_used TEXT NOT NULL,
    source TEXT NOT NULL,
    created_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    analysis_id INTEGER NOT NULL,
    is_correct INTEGER NOT NULL,
    notes TEXT,
    created_at INTEGER NOT NULL,
    FOREIGN KEY(analysis_id) REFERENCES analyses(id)
);
"""


def get_connection() -> sqlite3.Connection:
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    return conn


def init_db() -> None:
    conn = get_connection()
    try:
        conn.executescript(SCHEMA_SQL)
        conn.commit()
    finally:
        conn.close()


def insert_analysis(text: str, labels: List[str], evidence: Dict[str, Any], cues: Dict[str, int], model_used: str, source: str) -> int:
    payload = (
        text,
        json.dumps(labels, ensure_ascii=False),
        json.dumps(evidence, ensure_ascii=False),
        json.dumps(cues, ensure_ascii=False),
        model_used,
        source,
        int(time.time()),
    )
    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO analyses (text, labels_json, evidence_json, cues_json, model_used, source, created_at) VALUES (?,?,?,?,?,?,?)",
            payload,
        )
        conn.commit()
        return int(cur.lastrowid)
    finally:
        conn.close()


def insert_feedback(analysis_id: int, is_correct: bool, notes: Optional[str] = None) -> int:
    payload = (
        analysis_id,
        1 if is_correct else 0,
        notes or "",
        int(time.time()),
    )
    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO feedback (analysis_id, is_correct, notes, created_at) VALUES (?,?,?,?)",
            payload,
        )
        conn.commit()
        return int(cur.lastrowid)
    finally:
        conn.close()


def fetch_recent(limit: int = 100) -> List[Dict[str, Any]]:
    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute("SELECT id, text, labels_json, evidence_json, cues_json, model_used, source, created_at FROM analyses ORDER BY created_at DESC LIMIT ?", (limit,))
        rows = cur.fetchall()
        results: List[Dict[str, Any]] = []
        for r in rows:
            results.append({
                "id": r[0],
                "text": r[1],
                "labels": json.loads(r[2] or "[]"),
                "evidence": json.loads(r[3] or "{}"),
                "cues": json.loads(r[4] or "{}"),
                "model_used": r[5],
                "source": r[6],
                "created_at": r[7],
            })
        return results
    finally:
        conn.close()


def fetch_stats() -> Dict[str, Any]:
    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute("SELECT COUNT(1) FROM analyses")
        total = cur.fetchone()[0]

        cur.execute("SELECT labels_json FROM analyses")
        label_counts: Dict[str, int] = {}
        for (labels_json,) in cur.fetchall():
            for label in json.loads(labels_json or "[]"):
                label_counts[label] = label_counts.get(label, 0) + 1

        cur.execute("SELECT evidence_json FROM analyses")
        phrase_counts: Dict[str, int] = {}
        for (evidence_json,) in cur.fetchall():
            ev = json.loads(evidence_json or "{}")
            for lst in ev.values():
                for item in lst:
                    phrase = str(item.get("match", "")).lower()
                    if phrase:
                        phrase_counts[phrase] = phrase_counts.get(phrase, 0) + 1

        cur.execute("SELECT is_correct, COUNT(1) FROM feedback GROUP BY is_correct")
        fb = dict((int(k), int(v)) for k, v in cur.fetchall())

        return {
            "total": int(total),
            "label_counts": label_counts,
            "phrase_counts": phrase_counts,
            "feedback_counts": {"correct": fb.get(1, 0), "incorrect": fb.get(0, 0)},
        }
    finally:
        conn.close()


def fetch_texts_and_labels(feedback_filter: Optional[str] = None) -> List[Tuple[str, List[str]]]:
    """Return (text, labels) pairs from DB.

    feedback_filter:
      - None: all analyses
      - "correct": only analyses with feedback.is_correct = 1
      - "incorrect": only analyses with feedback.is_correct = 0
    """
    conn = get_connection()
    try:
        cur = conn.cursor()
        if feedback_filter == "correct":
            sql = (
                "SELECT a.text, a.labels_json FROM analyses a "
                "JOIN feedback f ON a.id = f.analysis_id AND f.is_correct = 1"
            )
            cur.execute(sql)
        elif feedback_filter == "incorrect":
            sql = (
                "SELECT a.text, a.labels_json FROM analyses a "
                "JOIN feedback f ON a.id = f.analysis_id AND f.is_correct = 0"
            )
            cur.execute(sql)
        else:
            cur.execute("SELECT text, labels_json FROM analyses")
        rows = cur.fetchall()
        out: List[Tuple[str, List[str]]] = []
        for text, labels_json in rows:
            labels = json.loads(labels_json or "[]")
            out.append((text, labels))
        return out
    finally:
        conn.close()
