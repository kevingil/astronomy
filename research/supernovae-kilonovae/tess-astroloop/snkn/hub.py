"""Pragmatic SQLite WAL Discovery Hub & Thread-Safe Archive Rate Limiter.

Provides a zero-dependency, single-file SQLite WAL context database (`runs/discovery_hub.db`)
that coordinates all 4 parallel discovery tiers, tracks every scanned galaxy-sector,
stores vetted detections & catalog cross-matches, logs automated next-gen model reflections,
and records live RAM/MPS telemetry for the Scanning & Discovery Dashboard.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class TokenBucketRateLimiter:
    """Thread-safe token bucket with shared adaptive HTTP 429/5xx cooldown backoff."""

    def __init__(self, rate_per_sec: float = 2.5, burst: int = 6, name: str = "mast"):
        self.rate = max(float(rate_per_sec), 0.1)
        self.capacity = max(float(burst), 1.0)
        self.tokens = self.capacity
        self.name = name
        self._last = time.monotonic()
        self._backoff_until = 0.0
        self._lock = threading.Lock()
        self.total_requests = 0
        self.backoff_events = 0
        self.total_wait_sec = 0.0

    def acquire(self) -> float:
        waited = 0.0
        while True:
            with self._lock:
                now = time.monotonic()
                if now < self._backoff_until:
                    sleep_s = min(self._backoff_until - now, 5.0)
                else:
                    elapsed = max(0.0, now - self._last)
                    self.tokens = min(self.capacity, self.tokens + elapsed * self.rate)
                    self._last = now
                    if self.tokens >= 1.0:
                        self.tokens -= 1.0
                        self.total_requests += 1
                        self.total_wait_sec += waited
                        return waited
                    sleep_s = (1.0 - self.tokens) / self.rate
            time.sleep(min(max(sleep_s, 0.02), 5.0))
            waited += min(max(sleep_s, 0.02), 5.0)

    def notify_backoff(self, seconds: float = 8.0) -> None:
        with self._lock:
            now = time.monotonic()
            self._backoff_until = max(self._backoff_until, now + max(1.0, float(seconds)))
            self.tokens = 0.0
            self.backoff_events += 1

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "name": self.name,
                "rate_per_sec": self.rate,
                "total_requests": self.total_requests,
                "backoff_events": self.backoff_events,
                "total_wait_sec": round(self.total_wait_sec, 2),
            }


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS targets (
    cube_id TEXT PRIMARY KEY,
    tier TEXT NOT NULL,
    glade_id INTEGER,
    ra REAL NOT NULL,
    dec REAL NOT NULL,
    sector INTEGER NOT NULL,
    camera INTEGER DEFAULT 0,
    ccd INTEGER DEFAULT 0,
    dL_mpc REAL,
    kmag REAL,
    abs_b REAL,
    gw_event TEXT DEFAULT '',
    gw_btjd REAL,
    priority REAL DEFAULT 0.0,
    status TEXT NOT NULL DEFAULT 'pending',
    score_1d REAL,
    score_3d REAL,
    unified_score REAL,
    offset_arcsec REAL,
    disposition TEXT DEFAULT '',
    error_msg TEXT DEFAULT '',
    updated_utc TEXT
);

CREATE INDEX IF NOT EXISTS idx_targets_tier_status_prio
    ON targets(tier, status, priority DESC);
CREATE INDEX IF NOT EXISTS idx_targets_sector_pos
    ON targets(sector, ra, dec);

CREATE TABLE IF NOT EXISTS detections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    cube_id TEXT NOT NULL UNIQUE,
    tier TEXT NOT NULL,
    ra REAL,
    dec REAL,
    sector INTEGER,
    dL_mpc REAL,
    kmag REAL,
    gw_event TEXT DEFAULT '',
    score_1d REAL,
    inv_1d REAL,
    disp_1d REAL,
    score_3d REAL,
    inv_3d REAL,
    unified_score REAL,
    t_peak REAL,
    duration_days REAL,
    peak_mag REAL,
    offset_arcsec REAL,
    x_px REAL,
    y_px REAL,
    track TEXT,
    disposition TEXT,
    is_novel INTEGER DEFAULT 0,
    bda_snr REAL,
    dipole_ratio REAL,
    host_df REAL,
    comp_df REAL,
    local_sky_exc REAL,
    catalog_matches TEXT DEFAULT '',
    ztf_summary TEXT DEFAULT '',
    vet_json TEXT DEFAULT '{}',
    created_utc TEXT
);

CREATE INDEX IF NOT EXISTS idx_detections_tier_novel
    ON detections(tier, is_novel DESC, unified_score DESC);

CREATE TABLE IF NOT EXISTS reflections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    tier TEXT DEFAULT 'all',
    category TEXT NOT NULL,
    cube_id TEXT DEFAULT '',
    observation TEXT NOT NULL,
    proposed_fix TEXT NOT NULL,
    status TEXT DEFAULT 'open',
    occurrences INTEGER DEFAULT 1,
    created_utc TEXT,
    updated_utc TEXT
);

CREATE INDEX IF NOT EXISTS idx_reflections_cat
    ON reflections(category, status);

CREATE TABLE IF NOT EXISTS telemetry (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_utc TEXT NOT NULL,
    tier TEXT NOT NULL DEFAULT 'all',
    scanned INTEGER DEFAULT 0,
    total INTEGER DEFAULT 0,
    triggers INTEGER DEFAULT 0,
    novel INTEGER DEFAULT 0,
    known_agn INTEGER DEFAULT 0,
    known_sn INTEGER DEFAULT 0,
    rejected INTEGER DEFAULT 0,
    ram_avail_gb REAL DEFAULT 0.0,
    mps_drv_gb REAL DEFAULT 0.0,
    gal_per_sec REAL DEFAULT 0.0
);
"""


class DiscoveryHub:
    """Thread-safe SQLite WAL discovery database for multi-tier transient searches."""

    def __init__(self, db_path: Path | str):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._write_lock = threading.Lock()
        self._local = threading.local()
        self._init_schema()

    def _conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA busy_timeout=15000;")
            conn.execute("PRAGMA temp_store=MEMORY;")
            self._local.conn = conn
        return conn

    def _init_schema(self) -> None:
        with self._write_lock:
            conn = self._conn()
            conn.executescript(SCHEMA_SQL)
            conn.commit()

    def close(self) -> None:
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            conn.close()
            self._local.conn = None

    def upsert_targets(self, rows: list[dict[str, Any]]) -> int:
        """Bulk insert targets (ignoring existing cube_ids). Returns count inserted."""
        if not rows:
            return 0
        now = utc_now_iso()
        sql = """
            INSERT OR IGNORE INTO targets (
                cube_id, tier, glade_id, ra, dec, sector, camera, ccd,
                dL_mpc, kmag, abs_b, gw_event, gw_btjd, priority, status, updated_utc
            ) VALUES (
                :cube_id, :tier, :glade_id, :ra, :dec, :sector, :camera, :ccd,
                :dL_mpc, :kmag, :abs_b, :gw_event, :gw_btjd, :priority, 'pending', :updated_utc
            )
        """
        payload = []
        for r in rows:
            payload.append(
                {
                    "cube_id": str(r["cube_id"]),
                    "tier": str(r["tier"]),
                    "glade_id": int(r["glade_id"]) if r.get("glade_id") is not None else None,
                    "ra": float(r["ra"]),
                    "dec": float(r["dec"]),
                    "sector": int(r["sector"]),
                    "camera": int(r.get("camera", 0) or 0),
                    "ccd": int(r.get("ccd", 0) or 0),
                    "dL_mpc": float(r["dL_mpc"]) if r.get("dL_mpc") is not None else None,
                    "kmag": float(r["kmag"]) if r.get("kmag") is not None else None,
                    "abs_b": float(r["abs_b"]) if r.get("abs_b") is not None else None,
                    "gw_event": str(r.get("gw_event", "") or ""),
                    "gw_btjd": float(r["gw_btjd"]) if r.get("gw_btjd") is not None else None,
                    "priority": float(r.get("priority", 0.0) or 0.0),
                    "updated_utc": now,
                }
            )
        with self._write_lock:
            conn = self._conn()
            before = conn.total_changes
            conn.executemany(sql, payload)
            conn.commit()
            return conn.total_changes - before

    def reset_stale_in_progress(self) -> int:
        """Reset any targets stuck in 'in_progress' from an interrupted run back to 'pending'."""
        with self._write_lock:
            conn = self._conn()
            cur = conn.execute(
                "UPDATE targets SET status='pending', updated_utc=? WHERE status='in_progress'",
                (utc_now_iso(),),
            )
            conn.commit()
            return cur.rowcount

    def claim_next_targets_weighted(
        self,
        tier_weights: dict[str, float],
        batch_size: int = 12,
    ) -> list[dict[str, Any]]:
        """Atomically claim a weighted batch of pending targets across all active tiers."""
        with self._write_lock:
            conn = self._conn()
            counts = {
                row["tier"]: int(row["n"])
                for row in conn.execute(
                    "SELECT tier, COUNT(*) AS n FROM targets WHERE status='pending' GROUP BY tier"
                ).fetchall()
            }
            active = {t: w for t, w in tier_weights.items() if counts.get(t, 0) > 0 and w > 0}
            if not active:
                return []
            total_w = sum(active.values())
            # Allocate slots proportionally (at least 1 slot per active tier if batch allows)
            alloc: dict[str, int] = {}
            rem = batch_size
            ordered = sorted(active.items(), key=lambda kv: -kv[1])
            for idx, (tier, w) in enumerate(ordered):
                if idx == len(ordered) - 1:
                    k = rem
                else:
                    k = max(1, int(round(batch_size * (w / total_w))))
                    k = min(k, rem)
                k = min(k, counts.get(tier, 0))
                alloc[tier] = k
                rem -= k
            # Spillover remaining slots to highest-weight tiers that still have pending rows
            for tier, _ in ordered:
                if rem <= 0:
                    break
                avail = counts.get(tier, 0) - alloc.get(tier, 0)
                if avail > 0:
                    add = min(rem, avail)
                    alloc[tier] = alloc.get(tier, 0) + add
                    rem -= add

            claimed: list[dict[str, Any]] = []
            now = utc_now_iso()
            for tier, k in alloc.items():
                if k <= 0:
                    continue
                rows = conn.execute(
                    """
                    SELECT * FROM targets
                    WHERE tier=? AND status='pending'
                    ORDER BY priority DESC, cube_id ASC
                    LIMIT ?
                    """,
                    (tier, k),
                ).fetchall()
                for r in rows:
                    d = dict(r)
                    claimed.append(d)
            if claimed:
                ids = [(now, c["cube_id"]) for c in claimed]
                conn.executemany(
                    "UPDATE targets SET status='in_progress', updated_utc=? WHERE cube_id=?",
                    ids,
                )
                conn.commit()
            return claimed

    def mark_target_done(
        self,
        cube_id: str,
        score_1d: float,
        score_3d: float,
        unified_score: float,
        offset_arcsec: float,
        disposition: str = "QUIET",
    ) -> None:
        with self._write_lock:
            conn = self._conn()
            conn.execute(
                """
                UPDATE targets
                SET status='done', score_1d=?, score_3d=?, unified_score=?,
                    offset_arcsec=?, disposition=?, updated_utc=?
                WHERE cube_id=?
                """,
                (
                    round(float(score_1d), 3),
                    round(float(score_3d), 3),
                    round(float(unified_score), 3),
                    round(float(offset_arcsec), 1),
                    str(disposition),
                    utc_now_iso(),
                    cube_id,
                ),
            )
            conn.commit()

    def mark_target_error(self, cube_id: str, error_msg: str, permanent: bool = True) -> None:
        status = "error" if permanent else "pending"
        with self._write_lock:
            conn = self._conn()
            conn.execute(
                "UPDATE targets SET status=?, error_msg=?, updated_utc=? WHERE cube_id=?",
                (status, str(error_msg)[:300], utc_now_iso(), cube_id),
            )
            conn.commit()

    def record_detection(self, det: dict[str, Any]) -> None:
        now = utc_now_iso()
        sql = """
            INSERT INTO detections (
                cube_id, tier, ra, dec, sector, dL_mpc, kmag, gw_event,
                score_1d, inv_1d, disp_1d, score_3d, inv_3d, unified_score,
                t_peak, duration_days, peak_mag, offset_arcsec, x_px, y_px, track,
                disposition, is_novel, bda_snr, dipole_ratio, host_df, comp_df,
                local_sky_exc, catalog_matches, ztf_summary, vet_json, created_utc
            ) VALUES (
                :cube_id, :tier, :ra, :dec, :sector, :dL_mpc, :kmag, :gw_event,
                :score_1d, :inv_1d, :disp_1d, :score_3d, :inv_3d, :unified_score,
                :t_peak, :duration_days, :peak_mag, :offset_arcsec, :x_px, :y_px, :track,
                :disposition, :is_novel, :bda_snr, :dipole_ratio, :host_df, :comp_df,
                :local_sky_exc, :catalog_matches, :ztf_summary, :vet_json, :created_utc
            )
            ON CONFLICT(cube_id) DO UPDATE SET
                score_1d=excluded.score_1d,
                inv_1d=excluded.inv_1d,
                disp_1d=excluded.disp_1d,
                score_3d=excluded.score_3d,
                inv_3d=excluded.inv_3d,
                unified_score=excluded.unified_score,
                t_peak=excluded.t_peak,
                duration_days=excluded.duration_days,
                peak_mag=excluded.peak_mag,
                offset_arcsec=excluded.offset_arcsec,
                x_px=excluded.x_px,
                y_px=excluded.y_px,
                track=excluded.track,
                disposition=excluded.disposition,
                is_novel=excluded.is_novel,
                bda_snr=excluded.bda_snr,
                dipole_ratio=excluded.dipole_ratio,
                host_df=excluded.host_df,
                comp_df=excluded.comp_df,
                local_sky_exc=excluded.local_sky_exc,
                catalog_matches=excluded.catalog_matches,
                ztf_summary=excluded.ztf_summary,
                vet_json=excluded.vet_json,
                created_utc=excluded.created_utc
        """
        payload = {
            "cube_id": str(det["cube_id"]),
            "tier": str(det["tier"]),
            "ra": float(det["ra"]),
            "dec": float(det["dec"]),
            "sector": int(det["sector"]),
            "dL_mpc": float(det["dL_mpc"]) if det.get("dL_mpc") is not None else None,
            "kmag": float(det["kmag"]) if det.get("kmag") is not None else None,
            "gw_event": str(det.get("gw_event", "") or ""),
            "score_1d": round(float(det.get("score_1d", 0.0)), 3),
            "inv_1d": round(float(det.get("inv_1d", 0.0)), 3),
            "disp_1d": round(float(det.get("disp_1d", 0.0)), 3),
            "score_3d": round(float(det.get("score_3d", 0.0)), 3),
            "inv_3d": round(float(det.get("inv_3d", 0.0)), 3),
            "unified_score": round(float(det.get("unified_score", 0.0)), 3),
            "t_peak": round(float(det.get("t_peak", 0.0)), 4),
            "duration_days": round(float(det.get("duration_days", 0.0)), 2),
            "peak_mag": round(float(det.get("peak_mag", 99.0)), 2),
            "offset_arcsec": round(float(det.get("offset_arcsec", 0.0)), 1),
            "x_px": round(float(det.get("x_px", 8.0)), 2),
            "y_px": round(float(det.get("y_px", 8.0)), 2),
            "track": str(det.get("track", "")),
            "disposition": str(det.get("disposition", "")),
            "is_novel": int(det.get("is_novel", 0)),
            "bda_snr": round(float(det.get("bda_snr", 0.0)), 2),
            "dipole_ratio": round(float(det.get("dipole_ratio", 0.0)), 2),
            "host_df": round(float(det.get("host_df", 0.0)), 4),
            "comp_df": round(float(det.get("comp_df", 0.0)), 4),
            "local_sky_exc": round(float(det.get("local_sky_exc", 0.0)), 1),
            "catalog_matches": str(det.get("catalog_matches", "")),
            "ztf_summary": str(det.get("ztf_summary", "")),
            "vet_json": json.dumps(det.get("vet_json", {})),
            "created_utc": now,
        }
        with self._write_lock:
            conn = self._conn()
            conn.execute(sql, payload)
            conn.commit()

    def log_reflection(
        self,
        category: str,
        observation: str,
        proposed_fix: str,
        tier: str = "all",
        cube_id: str = "",
        dedup_by_category: bool = True,
    ) -> None:
        """Record or increment a next-gen model / pipeline reflection."""
        now = utc_now_iso()
        with self._write_lock:
            conn = self._conn()
            if dedup_by_category:
                existing = conn.execute(
                    "SELECT id, occurrences, cube_id FROM reflections WHERE category=? LIMIT 1",
                    (category,),
                ).fetchone()
                if existing is not None:
                    cids = existing["cube_id"] or ""
                    if cube_id and cube_id not in cids and len(cids) < 160:
                        cids = f"{cids},{cube_id}" if cids else cube_id
                    conn.execute(
                        """
                        UPDATE reflections
                        SET occurrences=occurrences+1, cube_id=?, observation=?, updated_utc=?
                        WHERE id=?
                        """,
                        (cids, observation, now, existing["id"]),
                    )
                    conn.commit()
                    return
            conn.execute(
                """
                INSERT INTO reflections (tier, category, cube_id, observation, proposed_fix, status, occurrences, created_utc, updated_utc)
                VALUES (?, ?, ?, ?, ?, 'open', 1, ?, ?)
                """,
                (tier, category, cube_id, observation, proposed_fix, now, now),
            )
            conn.commit()

    def record_telemetry(
        self,
        ram_avail_gb: float,
        mps_drv_gb: float,
        gal_per_sec: float,
        tier: str = "all",
    ) -> None:
        now = utc_now_iso()
        with self._write_lock:
            conn = self._conn()
            if tier == "all":
                t_row = conn.execute(
                    "SELECT COUNT(*) AS tot, SUM(CASE WHEN status='done' THEN 1 ELSE 0 END) AS done FROM targets"
                ).fetchone()
                d_row = conn.execute(
                    """
                    SELECT
                        COUNT(*) AS trig,
                        SUM(CASE WHEN is_novel=1 THEN 1 ELSE 0 END) AS nov,
                        SUM(CASE WHEN disposition LIKE 'KNOWN_AGN%' THEN 1 ELSE 0 END) AS agn,
                        SUM(CASE WHEN disposition LIKE 'KNOWN_SN%' THEN 1 ELSE 0 END) AS sn,
                        SUM(CASE WHEN disposition LIKE 'REJECTED%' THEN 1 ELSE 0 END) AS rej
                    FROM detections
                    """
                ).fetchone()
            else:
                t_row = conn.execute(
                    "SELECT COUNT(*) AS tot, SUM(CASE WHEN status='done' THEN 1 ELSE 0 END) AS done FROM targets WHERE tier=?",
                    (tier,),
                ).fetchone()
                d_row = conn.execute(
                    """
                    SELECT
                        COUNT(*) AS trig,
                        SUM(CASE WHEN is_novel=1 THEN 1 ELSE 0 END) AS nov,
                        SUM(CASE WHEN disposition LIKE 'KNOWN_AGN%' THEN 1 ELSE 0 END) AS agn,
                        SUM(CASE WHEN disposition LIKE 'KNOWN_SN%' THEN 1 ELSE 0 END) AS sn,
                        SUM(CASE WHEN disposition LIKE 'REJECTED%' THEN 1 ELSE 0 END) AS rej
                    FROM detections WHERE tier=?
                    """,
                    (tier,),
                ).fetchone()
            conn.execute(
                """
                INSERT INTO telemetry (
                    ts_utc, tier, scanned, total, triggers, novel, known_agn, known_sn,
                    rejected, ram_avail_gb, mps_drv_gb, gal_per_sec
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    tier,
                    int(t_row["done"] or 0),
                    int(t_row["tot"] or 0),
                    int(d_row["trig"] or 0),
                    int(d_row["nov"] or 0),
                    int(d_row["agn"] or 0),
                    int(d_row["sn"] or 0),
                    int(d_row["rej"] or 0),
                    round(float(ram_avail_gb), 2),
                    round(float(mps_drv_gb), 2),
                    round(float(gal_per_sec), 3),
                ),
            )
            conn.commit()

    def get_summary(self) -> dict[str, Any]:
        """Return full structured snapshot for dashboards & CLI monitoring."""
        conn = self._conn()
        tier_rows = conn.execute(
            """
            SELECT
                tier,
                COUNT(*) AS total,
                SUM(CASE WHEN status='done' THEN 1 ELSE 0 END) AS done,
                SUM(CASE WHEN status='pending' THEN 1 ELSE 0 END) AS pending,
                SUM(CASE WHEN status='in_progress' THEN 1 ELSE 0 END) AS in_progress,
                SUM(CASE WHEN status='error' THEN 1 ELSE 0 END) AS errors,
                MIN(sector) AS min_sec,
                MAX(sector) AS max_sec
            FROM targets
            GROUP BY tier
            ORDER BY tier ASC
            """
        ).fetchall()

        det_counts = {
            r["tier"]: dict(r)
            for r in conn.execute(
                """
                SELECT
                    tier,
                    COUNT(*) AS triggers,
                    SUM(CASE WHEN is_novel=1 THEN 1 ELSE 0 END) AS novel,
                    SUM(CASE WHEN disposition LIKE 'KNOWN_AGN%' THEN 1 ELSE 0 END) AS known_agn,
                    SUM(CASE WHEN disposition LIKE 'KNOWN_SN%' THEN 1 ELSE 0 END) AS known_sn,
                    SUM(CASE WHEN disposition LIKE 'KNOWN_VAR%' OR disposition LIKE 'KNOWN_ASTROP%' THEN 1 ELSE 0 END) AS known_var,
                    SUM(CASE WHEN disposition LIKE 'REJECTED%' THEN 1 ELSE 0 END) AS rejected
                FROM detections
                GROUP BY tier
                """
            ).fetchall()
        }

        tiers = []
        for tr in tier_rows:
            d = dict(tr)
            dc = det_counts.get(d["tier"], {})
            d.update(
                {
                    "triggers": int(dc.get("triggers", 0) or 0),
                    "novel": int(dc.get("novel", 0) or 0),
                    "known_agn": int(dc.get("known_agn", 0) or 0),
                    "known_sn": int(dc.get("known_sn", 0) or 0),
                    "known_var": int(dc.get("known_var", 0) or 0),
                    "rejected": int(dc.get("rejected", 0) or 0),
                }
            )
            tiers.append(d)

        detections = [
            dict(r)
            for r in conn.execute(
                """
                SELECT * FROM detections
                ORDER BY
                    is_novel DESC,
                    CASE WHEN disposition LIKE 'REJECTED%' OR disposition = 'VETTED_INSTRUMENTAL' THEN 1 ELSE 0 END ASC,
                    unified_score DESC
                LIMIT 250
                """
            ).fetchall()
        ]

        reflections = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM reflections ORDER BY occurrences DESC, updated_utc DESC LIMIT 40"
            ).fetchall()
        ]

        telemetry = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM telemetry WHERE tier='all' ORDER BY id DESC LIMIT 60"
            ).fetchall()
        ][::-1]

        # Sample up to 900 sky points (rounded to 1 decimal) for fast, crisp RA/Dec map rendering
        sky_done = [
            {
                "cube_id": r["cube_id"],
                "tier": r["tier"],
                "ra": round(float(r["ra"]), 1),
                "dec": round(float(r["dec"]), 1),
                "status": "done",
            }
            for r in conn.execute(
                "SELECT cube_id, tier, ra, dec FROM targets WHERE status='done' ORDER BY updated_utc DESC LIMIT 600"
            ).fetchall()
        ]
        sky_pend = [
            {
                "cube_id": r["cube_id"],
                "tier": r["tier"],
                "ra": round(float(r["ra"]), 1),
                "dec": round(float(r["dec"]), 1),
                "status": "pending",
            }
            for r in conn.execute(
                "SELECT cube_id, tier, ra, dec FROM targets WHERE status='pending' ORDER BY priority DESC LIMIT 400"
            ).fetchall()
        ]

        return {
            "generated_utc": utc_now_iso(),
            "tiers": tiers,
            "detections": detections,
            "reflections": reflections,
            "telemetry": telemetry,
            "sky_points": sky_done + sky_pend,
        }
