import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

from agent_eval.evaluator import EvaluationResult


SCORES_DATABASE_DEFAULT_PATH = Path.home() / ".local" / "share" / "agent-eval" / "scores.db"

_CREATE_SCORES_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS scores (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id      TEXT NOT NULL,
    agent       TEXT NOT NULL DEFAULT '',
    tag         TEXT NOT NULL DEFAULT '',
    task        TEXT NOT NULL,
    scores_json TEXT NOT NULL,
    passed      INTEGER NOT NULL,
    timestamp   TEXT NOT NULL
)
"""

_CREATE_INDEX_RUN_ID_SQL = "CREATE INDEX IF NOT EXISTS idx_run_id ON scores (run_id)"
_CREATE_INDEX_AGENT_TAG_SQL = "CREATE INDEX IF NOT EXISTS idx_agent_tag ON scores (agent, tag)"
_CREATE_INDEX_TIMESTAMP_SQL = "CREATE INDEX IF NOT EXISTS idx_timestamp ON scores (timestamp)"

_INSERT_SCORE_SQL = """
INSERT INTO scores (run_id, agent, tag, task, scores_json, passed, timestamp)
VALUES (?, ?, ?, ?, ?, ?, ?)
"""

_SELECT_BY_RUN_ID_SQL = """
SELECT id, run_id, agent, tag, task, scores_json, passed, timestamp
FROM scores WHERE run_id = ? ORDER BY timestamp DESC
"""

_SELECT_BY_AGENT_SQL = """
SELECT id, run_id, agent, tag, task, scores_json, passed, timestamp
FROM scores WHERE agent = ? ORDER BY timestamp DESC LIMIT ?
"""

_SELECT_SINCE_CUTOFF_SQL = """
SELECT id, run_id, agent, tag, task, scores_json, passed, timestamp
FROM scores WHERE timestamp >= ? {agent_filter} ORDER BY timestamp DESC
"""


class ScoreStore:
    def __init__(self, database_path: Path = SCORES_DATABASE_DEFAULT_PATH):
        self._database_path = database_path
        self._database_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize_schema()

    def _open_connection(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self._database_path)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize_schema(self) -> None:
        with self._open_connection() as connection:
            connection.execute(_CREATE_SCORES_TABLE_SQL)
            connection.execute(_CREATE_INDEX_RUN_ID_SQL)
            connection.execute(_CREATE_INDEX_AGENT_TAG_SQL)
            connection.execute(_CREATE_INDEX_TIMESTAMP_SQL)

    def save(
        self,
        result: EvaluationResult,
        run_id: str,
        agent: str = "",
        tag: str = "",
    ) -> int:
        scores_payload = {
            "metrics": result.metrics,
            "metric_reasons": result.metric_reasons,
            "threshold_used": result.threshold_used,
        }
        with self._open_connection() as connection:
            cursor = connection.execute(
                _INSERT_SCORE_SQL,
                (run_id, agent, tag, result.task, json.dumps(scores_payload), int(result.passed), result.timestamp),
            )
            return cursor.lastrowid

    def load_by_run_id(self, run_id: str) -> list[dict]:
        with self._open_connection() as connection:
            rows = connection.execute(_SELECT_BY_RUN_ID_SQL, (run_id,)).fetchall()
        return [_row_to_dict(row) for row in rows]

    def load_by_agent(self, agent: str, limit: int = 100) -> list[dict]:
        with self._open_connection() as connection:
            rows = connection.execute(_SELECT_BY_AGENT_SQL, (agent, limit)).fetchall()
        return [_row_to_dict(row) for row in rows]

    def load_history(self, days: int, agent: str | None = None) -> list[dict]:
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
        if agent:
            query = _SELECT_SINCE_CUTOFF_SQL.format(agent_filter="AND agent = ?")
            params = (cutoff, agent)
        else:
            query = _SELECT_SINCE_CUTOFF_SQL.format(agent_filter="")
            params = (cutoff,)
        with self._open_connection() as connection:
            rows = connection.execute(query, params).fetchall()
        return [_row_to_dict(row) for row in rows]


def _row_to_dict(row: sqlite3.Row) -> dict:
    payload = json.loads(row["scores_json"])
    return {
        "id": row["id"],
        "run_id": row["run_id"],
        "agent": row["agent"],
        "tag": row["tag"],
        "task": row["task"],
        "metrics": payload.get("metrics", {}),
        "metric_reasons": payload.get("metric_reasons", {}),
        "threshold_used": payload.get("threshold_used", {}),
        "passed": bool(row["passed"]),
        "timestamp": row["timestamp"],
    }
