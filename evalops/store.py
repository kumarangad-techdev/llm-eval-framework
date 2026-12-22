"""SQLite persistence."""

import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY,
    experiment TEXT NOT NULL,
    git_commit TEXT,
    config_hash TEXT,
    dataset_version TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS scores (
    run_id INTEGER NOT NULL,
    case_id TEXT NOT NULL,
    metric TEXT NOT NULL,
    value REAL NOT NULL,
    passed INTEGER NOT NULL,
    reason TEXT,
    FOREIGN KEY(run_id) REFERENCES runs(id)
);
"""


class Store:
    def __init__(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path)
        self.connection.executescript(SCHEMA)

    def insert_run(
        self,
        experiment: str,
        git_commit: str,
        config_hash: str,
        dataset_version: str,
    ) -> int:
        cursor = self.connection.execute(
            "INSERT INTO runs(experiment, git_commit, config_hash, dataset_version) "
            "VALUES (?, ?, ?, ?)",
            (experiment, git_commit, config_hash, dataset_version),
        )
        self.connection.commit()
        return int(cursor.lastrowid)

    def close(self) -> None:
        self.connection.close()
