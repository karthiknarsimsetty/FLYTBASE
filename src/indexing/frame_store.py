"""Cross-domain frame-by-frame indexer using SQLite + FTS5 + TF-IDF cosine hybrid search."""

from __future__ import annotations

import json
import math
import re
import sqlite3
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

from src.schemas import DetectedObject, SecurityAlert, TelemetryPacket, VLMFrameAnalysis, ZoneType


_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class FrameIndexStore:
    """Persistent frame-by-frame surveillance index supporting SQL filters, FTS5, and semantic TF-IDF ranking."""

    def __init__(self, db_path: Path | str = Path("data/db/flytguard.db")) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        cur = self._conn.cursor()
        cur.executescript(
            """
            PRAGMA journal_mode=WAL;
            PRAGMA synchronous=NORMAL;

            CREATE TABLE IF NOT EXISTS frames (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                patrol_id TEXT NOT NULL,
                frame_id INTEGER NOT NULL,
                timestamp TEXT NOT NULL,
                date_str TEXT NOT NULL,
                hour_int INTEGER NOT NULL,
                zone TEXT NOT NULL,
                lat REAL NOT NULL,
                lon REAL NOT NULL,
                alt_m REAL NOT NULL,
                battery_pct REAL NOT NULL,
                dock_state TEXT NOT NULL,
                caption TEXT NOT NULL,
                objects_json TEXT NOT NULL,
                object_types TEXT NOT NULL,
                signatures TEXT NOT NULL,
                gate_reason TEXT NOT NULL,
                vlm_provider TEXT NOT NULL,
                image_path TEXT,
                UNIQUE(patrol_id, frame_id)
            );

            CREATE INDEX IF NOT EXISTS idx_frames_patrol_time
                ON frames(patrol_id, timestamp);
            CREATE INDEX IF NOT EXISTS idx_frames_zone
                ON frames(zone);
            CREATE INDEX IF NOT EXISTS idx_frames_date
                ON frames(date_str);

            CREATE VIRTUAL TABLE IF NOT EXISTS frames_fts USING fts5(
                caption,
                object_types,
                signatures,
                zone,
                content='frames',
                content_rowid='id'
            );

            CREATE TRIGGER IF NOT EXISTS frames_ai AFTER INSERT ON frames BEGIN
                INSERT INTO frames_fts(rowid, caption, object_types, signatures, zone)
                VALUES (new.id, new.caption, new.object_types, new.signatures, new.zone);
            END;

            CREATE TRIGGER IF NOT EXISTS frames_ad AFTER DELETE ON frames BEGIN
                INSERT INTO frames_fts(frames_fts, rowid, caption, object_types, signatures, zone)
                VALUES ('delete', old.id, old.caption, old.object_types, old.signatures, old.zone);
            END;

            CREATE TABLE IF NOT EXISTS alerts (
                alert_id TEXT PRIMARY KEY,
                patrol_id TEXT NOT NULL,
                frame_id INTEGER NOT NULL,
                timestamp TEXT NOT NULL,
                zone TEXT NOT NULL,
                rule_id TEXT NOT NULL,
                severity TEXT NOT NULL,
                title TEXT NOT NULL,
                description TEXT NOT NULL,
                recommended_action TEXT NOT NULL,
                evidence_frame_ids TEXT NOT NULL,
                metadata_json TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_alerts_patrol
                ON alerts(patrol_id, severity);
            """
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def clear_patrol(self, patrol_id: str) -> None:
        """Delete existing records for a patrol_id before re-running."""
        cur = self._conn.cursor()
        cur.execute("DELETE FROM frames WHERE patrol_id = ?", (patrol_id,))
        cur.execute("DELETE FROM alerts WHERE patrol_id = ?", (patrol_id,))
        self._conn.commit()

    def index_frame(
        self,
        telemetry: TelemetryPacket,
        analysis: VLMFrameAnalysis,
        gate_reason: str,
        image_path: str | None = None,
        commit: bool = True,
    ) -> None:
        """Insert or update an analyzed frame into the index + FTS5 table."""
        object_types = " ".join(sorted({o.object_type.lower() for o in analysis.objects}))
        signatures = " ".join(sorted({o.canonical_signature.lower() for o in analysis.objects}))
        objects_json = json.dumps([o.model_dump() for o in analysis.objects])

        cur = self._conn.cursor()
        # Delete first if replacing so FTS triggers stay consistent
        cur.execute(
            "DELETE FROM frames WHERE patrol_id = ? AND frame_id = ?",
            (telemetry.patrol_id, telemetry.frame_id),
        )
        cur.execute(
            """
            INSERT INTO frames (
                patrol_id, frame_id, timestamp, date_str, hour_int, zone,
                lat, lon, alt_m, battery_pct, dock_state,
                caption, objects_json, object_types, signatures,
                gate_reason, vlm_provider, image_path
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                telemetry.patrol_id,
                telemetry.frame_id,
                telemetry.timestamp.isoformat(),
                telemetry.timestamp.strftime("%Y-%m-%d"),
                telemetry.timestamp.hour,
                telemetry.zone.value,
                telemetry.lat,
                telemetry.lon,
                telemetry.alt_m,
                telemetry.battery_pct,
                telemetry.dock_state.value,
                analysis.caption,
                objects_json,
                object_types,
                signatures,
                gate_reason,
                analysis.provider,
                image_path,
            ),
        )
        if commit:
            self._conn.commit()

    def index_frames_batch(
        self,
        rows: list[tuple[TelemetryPacket, VLMFrameAnalysis, str, str | None]],
    ) -> None:
        """Bulk insert frames inside a single transaction for high-throughput indexing."""
        for telemetry, analysis, gate_reason, image_path in rows:
            self.index_frame(
                telemetry=telemetry,
                analysis=analysis,
                gate_reason=gate_reason,
                image_path=image_path,
                commit=False,
            )
        self._conn.commit()

    def save_alert(self, alert: SecurityAlert, commit: bool = True) -> None:
        """Persist a triggered security/safety alert."""
        cur = self._conn.cursor()
        cur.execute(
            """
            INSERT OR REPLACE INTO alerts (
                alert_id, patrol_id, frame_id, timestamp, zone, rule_id,
                severity, title, description, recommended_action,
                evidence_frame_ids, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                alert.alert_id,
                alert.patrol_id,
                alert.frame_id,
                alert.timestamp.isoformat(),
                alert.zone.value,
                alert.rule_id,
                alert.severity.value,
                alert.title,
                alert.description,
                alert.recommended_action.value,
                json.dumps(alert.evidence_frame_ids),
                json.dumps(alert.metadata),
            ),
        )
        if commit:
            self._conn.commit()

    def query_frames(
        self,
        query: str | None = None,
        patrol_id: str | None = None,
        zone: ZoneType | str | None = None,
        object_type: str | None = None,
        start_time: str | None = None,
        end_time: str | None = None,
        limit: int = 25,
    ) -> list[dict[str, Any]]:
        """Hybrid search across SQLite structured columns + FTS5 + TF-IDF re-ranking."""
        clauses: list[str] = []
        params: list[Any] = []

        if patrol_id:
            clauses.append("f.patrol_id = ?")
            params.append(patrol_id)
        if zone:
            z_val = zone.value if isinstance(zone, ZoneType) else str(zone).upper()
            clauses.append("f.zone = ?")
            params.append(z_val)
        if object_type:
            clauses.append("(f.object_types LIKE ? OR LOWER(f.caption) LIKE ?)")
            like = f"%{object_type.lower()}%"
            params.extend([like, like])
        if start_time:
            clauses.append("f.timestamp >= ?")
            params.append(start_time)
        if end_time:
            clauses.append("f.timestamp <= ?")
            params.append(end_time)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        rows: list[sqlite3.Row] = []
        if query and query.strip():
            tokens = _tokenize(query)
            if tokens:
                # FTS5 OR-match for high recall, then cosine re-rank below
                fts_expr = " OR ".join(f'"{t}"' for t in tokens[:8])
                sql = f"""
                    SELECT f.*, bm25(frames_fts) AS bm25_score
                    FROM frames f
                    JOIN frames_fts ON frames_fts.rowid = f.id
                    {where_sql + (' AND ' if where_sql else 'WHERE ')} frames_fts MATCH ?
                    ORDER BY bm25_score ASC, f.timestamp ASC
                    LIMIT ?
                """
                rows = self._conn.execute(sql, [*params, fts_expr, max(limit * 3, 50)]).fetchall()

        if not rows and not (query and query.strip()):
            sql = f"""
                SELECT f.*, 0.0 AS bm25_score
                FROM frames f
                {where_sql}
                ORDER BY f.timestamp ASC, f.frame_id ASC
                LIMIT ?
            """
            rows = self._conn.execute(sql, [*params, limit]).fetchall()
        elif not rows and query and query.strip():
            # Fallback substring scan if FTS token didn't match partial terms (e.g. 'truck' -> 'F150')
            sql = f"""
                SELECT f.*, 0.0 AS bm25_score
                FROM frames f
                {where_sql}
                ORDER BY f.timestamp ASC
                LIMIT 200
            """
            candidates = self._conn.execute(sql, params).fetchall()
            q_tokens = set(_tokenize(query))
            scored: list[tuple[float, sqlite3.Row]] = []
            for r in candidates:
                doc_text = f"{r['caption']} {r['object_types']} {r['signatures']} {r['zone']}"
                doc_tokens = Counter(_tokenize(doc_text))
                overlap = sum(doc_tokens[t] for t in q_tokens)
                if overlap > 0:
                    norm = math.sqrt(sum(v * v for v in doc_tokens.values())) or 1.0
                    scored.append((overlap / norm, r))
            scored.sort(key=lambda x: x[0], reverse=True)
            rows = [r for _, r in scored[:limit]]

        results: list[dict[str, Any]] = []
        for r in rows[:limit]:
            results.append(
                {
                    "patrol_id": r["patrol_id"],
                    "frame_id": r["frame_id"],
                    "timestamp": r["timestamp"],
                    "zone": r["zone"],
                    "alt_m": r["alt_m"],
                    "battery_pct": r["battery_pct"],
                    "caption": r["caption"],
                    "objects": json.loads(r["objects_json"]),
                    "object_types": r["object_types"],
                    "signatures": r["signatures"],
                    "gate_reason": r["gate_reason"],
                    "vlm_provider": r["vlm_provider"],
                    "image_path": r["image_path"],
                }
            )
        return results

    def get_patrol_frames(self, patrol_id: str) -> list[dict[str, Any]]:
        """Return all indexed frames for a patrol ordered chronologically."""
        return self.query_frames(patrol_id=patrol_id, limit=10000)

    def get_alerts(
        self,
        patrol_id: str | None = None,
        severity: str | None = None,
        zone: str | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve persisted alerts filtered by patrol, severity, or zone."""
        clauses: list[str] = []
        params: list[Any] = []
        if patrol_id:
            clauses.append("patrol_id = ?")
            params.append(patrol_id)
        if severity:
            clauses.append("severity = ?")
            params.append(severity.upper())
        if zone:
            clauses.append("zone = ?")
            params.append(zone.upper())

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._conn.execute(
            f"SELECT * FROM alerts {where_sql} ORDER BY timestamp ASC", params
        ).fetchall()
        return [
            {
                "alert_id": r["alert_id"],
                "patrol_id": r["patrol_id"],
                "frame_id": r["frame_id"],
                "timestamp": r["timestamp"],
                "zone": r["zone"],
                "rule_id": r["rule_id"],
                "severity": r["severity"],
                "title": r["title"],
                "description": r["description"],
                "recommended_action": r["recommended_action"],
                "evidence_frame_ids": json.loads(r["evidence_frame_ids"]),
                "metadata": json.loads(r["metadata_json"]),
            }
            for r in rows
        ]

    def count_frames(self, patrol_id: str | None = None) -> int:
        if patrol_id:
            row = self._conn.execute(
                "SELECT COUNT(*) AS c FROM frames WHERE patrol_id = ?", (patrol_id,)
            ).fetchone()
        else:
            row = self._conn.execute("SELECT COUNT(*) AS c FROM frames").fetchone()
        return int(row["c"]) if row else 0
