"""SQLite store: finished runs (the whole evidence bundle, so a report can be re-rendered, exported or diffed
later) and watched topics for the weekly mode."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    question TEXT NOT NULL,
    title TEXT,
    created TEXT NOT NULL,
    method TEXT,
    faithfulness REAL,
    n_sources INTEGER,
    n_claims INTEGER,
    watch_id INTEGER,
    bundle TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS watches (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    question TEXT NOT NULL,
    every_days REAL NOT NULL DEFAULT 7,
    created TEXT NOT NULL,
    last_run TEXT,
    last_run_id TEXT,
    active INTEGER NOT NULL DEFAULT 1,
    demo INTEGER NOT NULL DEFAULT 0
);
"""


class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self._lock = threading.Lock()

    # ---------------------------------------------------------------- runs
    def save_run(self, bundle: dict, watch_id: int | None = None) -> None:
        r = bundle["report"]
        with self._lock, self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO runs (id, question, title, created, method, faithfulness, n_sources, n_claims,"
                " watch_id, bundle) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (r["run_id"], r["question"], r["title"], r["created"], r["method"], r["faithfulness"]["mean_score"],
                 r["stats"].get("sources_cited", 0), r["stats"].get("claims", 0), watch_id,
                 json.dumps(bundle, ensure_ascii=False)))

    def runs(self, limit: int = 50) -> list[dict]:
        rows = self.db.execute("SELECT id, question, title, created, method, faithfulness, n_sources, n_claims, watch_id"
                               " FROM runs ORDER BY created DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]

    def bundle(self, run_id: str) -> dict | None:
        row = self.db.execute("SELECT bundle FROM runs WHERE id = ?", (run_id,)).fetchone()
        return json.loads(row["bundle"]) if row else None

    def delete_run(self, run_id: str) -> None:
        with self._lock, self.db:
            self.db.execute("DELETE FROM runs WHERE id = ?", (run_id,))

    def set_watch(self, run_id: str, watch_id: int) -> None:
        with self._lock, self.db:
            self.db.execute("UPDATE runs SET watch_id = ? WHERE id = ?", (watch_id, run_id))

    # ---------------------------------------------------------------- watches
    def add_watch(self, question: str, every_days: float, demo: bool = False) -> int:
        with self._lock, self.db:
            cur = self.db.execute("INSERT INTO watches (question, every_days, created, demo) VALUES (?,?,?,?)",
                                  (question, every_days, datetime.now().isoformat(timespec="seconds"), int(demo)))
            return int(cur.lastrowid)

    def watches(self, active_only: bool = True) -> list[dict]:
        q = "SELECT * FROM watches" + (" WHERE active = 1" if active_only else "") + " ORDER BY id"
        return [dict(r) for r in self.db.execute(q).fetchall()]

    def watch(self, watch_id: int) -> dict | None:
        row = self.db.execute("SELECT * FROM watches WHERE id = ?", (watch_id,)).fetchone()
        return dict(row) if row else None

    def watch_runs(self, watch_id: int) -> list[dict]:
        rows = self.db.execute("SELECT id, created, faithfulness FROM runs WHERE watch_id = ? ORDER BY created",
                               (watch_id,)).fetchall()
        return [dict(r) for r in rows]

    def touch_watch(self, watch_id: int, run_id: str) -> None:
        with self._lock, self.db:
            self.db.execute("UPDATE watches SET last_run = ?, last_run_id = ? WHERE id = ?",
                            (datetime.now().isoformat(timespec="seconds"), run_id, watch_id))

    def stop_watch(self, watch_id: int) -> None:
        with self._lock, self.db:
            self.db.execute("UPDATE watches SET active = 0 WHERE id = ?", (watch_id,))

    def close(self) -> None:
        self.db.close()
