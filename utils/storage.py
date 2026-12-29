import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from experiments.base import SimulationResult


DEFAULT_DATABASE = Path(__file__).resolve().parents[1] / "data" / "vplab.sqlite3"


def _connect(db_path=None):
    database = Path(db_path) if db_path else DEFAULT_DATABASE
    database.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(database)
    connection.row_factory = sqlite3.Row
    return connection


@contextmanager
def _connection(db_path=None):
    connection = _connect(db_path)
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def initialize_storage(db_path=None):
    with _connection(db_path) as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS experiment_runs (
                id INTEGER PRIMARY KEY,
                student TEXT NOT NULL COLLATE NOCASE,
                experiment_key TEXT NOT NULL,
                created_at TEXT NOT NULL,
                language TEXT NOT NULL,
                parameters_json TEXT NOT NULL,
                result_json TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_runs_student_date
                ON experiment_runs(student, created_at DESC);
            CREATE TABLE IF NOT EXISTS quiz_scores (
                id INTEGER PRIMARY KEY,
                student TEXT NOT NULL COLLATE NOCASE,
                experiment_key TEXT,
                difficulty TEXT NOT NULL,
                score INTEGER NOT NULL,
                total INTEGER NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_quiz_student_date
                ON quiz_scores(student, created_at DESC);
            """
        )


def _validate_student(student):
    cleaned = student.strip()
    if not cleaned:
        raise ValueError("Enter a student profile name before saving progress.")
    if len(cleaned) > 64:
        raise ValueError("Student profile names must be 64 characters or fewer.")
    return cleaned


def _result_to_json(result):
    payload = {
        "x": np.asarray(result.x).tolist(),
        "y": np.asarray(result.y).tolist(),
        "x_label": result.x_label,
        "y_label": result.y_label,
        "title": result.title,
        "series": {
            name: np.asarray(values).tolist()
            for name, values in result.series.items()
        },
        "equation": result.equation,
        "notes": result.notes,
    }
    return json.dumps(payload, ensure_ascii=False, allow_nan=True)


def save_experiment_run(
    student, experiment_key, parameters, result, language, db_path=None
):
    student = _validate_student(student)
    parameter_json = json.dumps(parameters, ensure_ascii=False, allow_nan=False)
    result_json = _result_to_json(result)
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with _connection(db_path) as connection:
        cursor = connection.execute(
            """
            INSERT INTO experiment_runs
                (student, experiment_key, created_at, language, parameters_json, result_json)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                student, experiment_key, created_at, language,
                parameter_json, result_json,
            ),
        )
        return int(cursor.lastrowid)


def list_experiment_runs(student, limit=20, db_path=None):
    student = _validate_student(student)
    with _connection(db_path) as connection:
        rows = connection.execute(
            """
            SELECT id, student, experiment_key, created_at, language, parameters_json,
                   result_json
            FROM experiment_runs
            WHERE student = ?
            ORDER BY created_at DESC, id DESC
            LIMIT ?
            """,
            (student, max(1, min(int(limit), 100))),
        ).fetchall()
    return [
        {
            **dict(row),
            "parameters": json.loads(row["parameters_json"]),
            "result": json.loads(row["result_json"]),
        }
        for row in rows
    ]


def result_from_record(record):
    payload = record["result"] if "result" in record else json.loads(record["result_json"])
    return SimulationResult(
        x=np.asarray(payload["x"], dtype=float),
        y=np.asarray(payload["y"], dtype=float),
        x_label=payload["x_label"],
        y_label=payload["y_label"],
        title=payload["title"],
        series={
            name: np.asarray(values, dtype=float)
            for name, values in payload["series"].items()
        },
        equation=payload["equation"],
        notes=payload.get("notes", ""),
    )


def save_quiz_score(
    student, experiment_key, difficulty, score, total, db_path=None
):
    student = _validate_student(student)
    if total < 1 or score < 0 or score > total:
        raise ValueError("Quiz score must be between zero and the total question count.")
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with _connection(db_path) as connection:
        cursor = connection.execute(
            """
            INSERT INTO quiz_scores
                (student, experiment_key, difficulty, score, total, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (student, experiment_key, difficulty, int(score), int(total), created_at),
        )
        return int(cursor.lastrowid)


def list_quiz_scores(student, limit=20, db_path=None):
    student = _validate_student(student)
    with _connect(db_path) as connection:
        rows = connection.execute(
            """
            SELECT id, student, experiment_key, difficulty, score, total, created_at
            FROM quiz_scores
            WHERE student = ?
            ORDER BY created_at DESC, id DESC
            LIMIT ?
            """,
            (student, max(1, min(int(limit), 100))),
        ).fetchall()
    return [dict(row) for row in rows]


def profile_progress(student, db_path=None):
    student = _validate_student(student)
    with _connection(db_path) as connection:
        row = connection.execute(
            """
            SELECT
                (SELECT COUNT(*) FROM experiment_runs WHERE student = ?) AS run_count,
                (SELECT COUNT(*) FROM quiz_scores WHERE student = ?) AS quiz_count,
                (SELECT MAX(100.0 * score / total)
                 FROM quiz_scores WHERE student = ?) AS best_percent
            """,
            (student, student, student),
        ).fetchone()
    return dict(row)
