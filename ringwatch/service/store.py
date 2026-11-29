"""Mutable state: case status, decisions, audit log, record corrections, knowledge-base edits,
Memory Gate runs. SQLAlchemy so tests run on SQLite and production runs on Postgres.

Graph queries use the Apache AGE extension when the database has it, and fall back to a
plain edge table with recursive SQL otherwise (the PRD's agreed fallback).
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone

from sqlalchemy import (JSON, Column, DateTime, Integer, MetaData, String, Table, Text, create_engine,
                        insert, select, text, update)

meta = MetaData()

case_status = Table("case_status", meta,
                    Column("case_id", String(32), primary_key=True),
                    Column("status", String(32), nullable=False),
                    Column("assignee", String(128)),
                    Column("updated_at", DateTime(timezone=True)))
decisions = Table("decisions", meta,
                  Column("id", Integer, primary_key=True, autoincrement=True),
                  Column("case_id", String(32)), Column("application_id", String(32)),
                  Column("action", String(48)), Column("reason_code", String(64)), Column("note", Text),
                  Column("status", String(32)),  # requested | approved | rejected | done
                  Column("requested_by", String(128)), Column("requested_role", String(48)),
                  Column("approved_by", String(128)), Column("approved_role", String(48)),
                  Column("model_version", String(48)), Column("created_at", DateTime(timezone=True)),
                  Column("updated_at", DateTime(timezone=True)))
audit = Table("audit", meta,
              Column("id", Integer, primary_key=True, autoincrement=True),
              Column("actor", String(128)), Column("role", String(48)), Column("action", String(64)),
              Column("object_id", String(64)), Column("detail", JSON), Column("model_version", String(48)),
              Column("created_at", DateTime(timezone=True)))
record_overrides = Table("record_overrides", meta,
                         Column("record_id", String(64), primary_key=True),
                         Column("state", String(16)),  # deleted | corrected
                         Column("content", Text), Column("reason", Text),
                         Column("created_at", DateTime(timezone=True)))
kb_overrides = Table("kb_overrides", meta,
                     Column("section_id", String(64), primary_key=True),
                     Column("content", Text), Column("created_at", DateTime(timezone=True)))
gate_runs = Table("gate_runs", meta,
                  Column("id", Integer, primary_key=True, autoincrement=True),
                  Column("created_at", DateTime(timezone=True)), Column("results", JSON))
usage = Table("usage", meta,
              Column("day", String(10), primary_key=True), Column("key", String(128), primary_key=True),
              Column("count", Integer, nullable=False))
intake = Table("intake", meta,
               Column("id", String(32), primary_key=True),
               Column("created_at", DateTime(timezone=True)), Column("updated_at", DateTime(timezone=True)),
               Column("kind", String(16)),  # honest | ring_like (synthetic ground truth, never shown to models)
               Column("stage", String(24)), Column("payload", JSON), Column("result", JSON),
               Column("case_id", String(32)), Column("history", JSON))
settings = Table("settings", meta,
                 Column("key", String(64), primary_key=True), Column("value", JSON))
live_cases = Table("live_cases", meta,
                   Column("case_id", String(32), primary_key=True),
                   Column("created_at", DateTime(timezone=True)), Column("updated_at", DateTime(timezone=True)),
                   Column("applications", JSON), Column("shared_entities", JSON), Column("risk", JSON))
edges = Table("edges", meta,
              Column("application_id", String(32), index=True), Column("rel", String(24)),
              Column("entity", String(64), index=True))


def now():
    return datetime.now(timezone.utc)


class Store:
    def __init__(self, url: str | None = None):
        url = url or os.environ.get("DATABASE_URL", "sqlite:///ringwatch.db")
        if url.startswith("postgres://"):
            url = url.replace("postgres://", "postgresql+psycopg://", 1)
        elif url.startswith("postgresql://"):
            url = url.replace("postgresql://", "postgresql+psycopg://", 1)
        self.url = url
        self.engine = create_engine(url, pool_pre_ping=True, future=True)
        # The database may still be starting when the API boots: retry for up to ~60 seconds
        for attempt in range(12):
            try:
                meta.create_all(self.engine)
                break
            except Exception:  # noqa: BLE001
                if attempt == 11:
                    raise
                time.sleep(5)
        self.graph_backend = "sql"
        self.age_apps: set = set()

    # ---------------------------------------------------------------- graph
    def load_edges(self, links, age_subset: set | None = None) -> None:
        """Full graph goes to the SQL edge table. The AGE graph holds the investigation subgraph
        (case and alert applications plus their direct links) to keep startup quick."""
        with self.engine.begin() as c:
            n = c.execute(select(edges.c.application_id).limit(1)).first()
            if n is None:
                rows = links[~links.super_node][["application_id", "rel", "entity"]].astype(str).to_dict("records")
                for i in range(0, len(rows), 5000):
                    c.execute(insert(edges), rows[i:i + 5000])
        self.age_apps = set(age_subset or [])
        if self.engine.dialect.name == "postgresql":
            self._try_age(age_subset)

    def _try_age(self, subset: set | None) -> None:
        try:
            with self.engine.begin() as c:
                c.execute(text("CREATE EXTENSION IF NOT EXISTS age"))
                c.execute(text("LOAD 'age'"))
                c.execute(text('SET search_path = ag_catalog, "$user", public'))
                exists = c.execute(text("SELECT count(*) FROM ag_catalog.ag_graph WHERE name = 'ringwatch'")).scalar()
                if not exists:
                    c.execute(text("SELECT create_graph('ringwatch')"))
                    # Bulk load as (Application)-[:LINK {rel}]->(Entity)
                    rows = c.execute(text("SELECT application_id, rel, entity FROM public.edges")).fetchall()
                    if subset:
                        keep = {(r[1], r[2]) for r in rows if r[0] in subset}
                        rows = [r for r in rows if (r[1], r[2]) in keep]
                    apps = sorted({r[0] for r in rows})
                    ents = sorted({(r[1], r[2]) for r in rows})
                    for i in range(0, len(apps), 500):
                        batch = ",".join(f"{{id:'{a}'}}" for a in apps[i:i + 500])
                        c.exec_driver_sql(f"SELECT * FROM cypher('ringwatch', $$ UNWIND [{batch}] AS m CREATE (:Application {{id: m.id}}) $$) AS (v agtype)")
                    for i in range(0, len(ents), 500):
                        batch = ",".join(f"{{id:'{e[1]}', rel:'{e[0]}'}}" for e in ents[i:i + 500])
                        c.exec_driver_sql(f"SELECT * FROM cypher('ringwatch', $$ UNWIND [{batch}] AS m CREATE (:Entity {{id: m.id, rel: m.rel}}) $$) AS (v agtype)")
                    for i in range(0, len(rows), 500):
                        batch = ",".join(f"{{a:'{r[0]}', e:'{r[2]}', rel:'{r[1]}'}}" for r in rows[i:i + 500])
                        c.exec_driver_sql(
                            "SELECT * FROM cypher('ringwatch', $$ UNWIND [" + batch + "] AS m "
                            "MATCH (a:Application {id: m.a}), (e:Entity {id: m.e, rel: m.rel}) "
                            "CREATE (a)-[:LINK {rel: m.rel}]->(e) $$) AS (v agtype)")
            self.graph_backend = "age"
        except Exception as exc:  # extension missing or not permitted: keep the SQL fallback
            self.graph_backend = f"sql (AGE unavailable: {type(exc).__name__})"
            import logging
            logging.getLogger("ringwatch").warning("AGE graph load failed, using SQL fallback: %s", str(exc)[:500])

    def neighbourhood(self, application_id: str, limit: int = 60) -> list[dict]:
        """Applications sharing any non-super-node entity with this one (one hop through an entity)."""
        if self.graph_backend == "age" and application_id in self.age_apps:
            safe = "".join(ch for ch in application_id if ch.isalnum() or ch == "-")
            q = ("SELECT * FROM cypher('ringwatch', $$ MATCH (a:Application {id: '" + safe +
                 "'})-[l:LINK]->(e:Entity)<-[:LINK]-(b:Application) RETURN b.id, l.rel, e.id LIMIT " + str(int(limit)) +
                 " $$) AS (b agtype, rel agtype, e agtype)")
            with self.engine.begin() as c:
                c.execute(text("LOAD 'age'"))
                c.execute(text('SET search_path = ag_catalog, "$user", public'))
                rows = c.exec_driver_sql(q).fetchall()
            return [{"application_id": json.loads(r[0]), "rel": json.loads(r[1]), "entity": json.loads(r[2])} for r in rows]
        q = text("""
            WITH mine AS (SELECT rel, entity FROM edges WHERE application_id = :a)
            SELECT e.application_id, e.rel, e.entity FROM edges e
            JOIN mine m ON e.rel = m.rel AND e.entity = m.entity
            WHERE e.application_id <> :a LIMIT :n""")
        with self.engine.begin() as c:
            return [dict(r._mapping) for r in c.execute(q, {"a": application_id, "n": limit})]

    # ---------------------------------------------------------------- cases and decisions
    def init_cases(self, case_ids: list[str]) -> None:
        with self.engine.begin() as c:
            have = {r[0] for r in c.execute(select(case_status.c.case_id))}
            new = [{"case_id": cid, "status": "new", "assignee": None, "updated_at": now()}
                   for cid in case_ids if cid not in have]
            if new:
                c.execute(insert(case_status), new)

    def case_statuses(self) -> dict:
        with self.engine.begin() as c:
            return {r.case_id: {"status": r.status, "assignee": r.assignee,
                                "updated_at": r.updated_at.isoformat() if r.updated_at else None}
                    for r in c.execute(select(case_status))}

    def set_case_status(self, case_id: str, status: str, assignee: str | None = None) -> None:
        with self.engine.begin() as c:
            c.execute(update(case_status).where(case_status.c.case_id == case_id)
                      .values(status=status, assignee=assignee, updated_at=now()))

    def add_decision(self, **row) -> int:
        row.update(created_at=now(), updated_at=now())
        with self.engine.begin() as c:
            return c.execute(insert(decisions).returning(decisions.c.id), row).scalar_one()

    def update_decision(self, decision_id: int, **values) -> None:
        values["updated_at"] = now()
        with self.engine.begin() as c:
            c.execute(update(decisions).where(decisions.c.id == decision_id).values(**values))

    def get_decision(self, decision_id: int) -> dict | None:
        with self.engine.begin() as c:
            r = c.execute(select(decisions).where(decisions.c.id == decision_id)).first()
            return dict(r._mapping) if r else None

    def list_decisions(self, case_id: str | None = None) -> list[dict]:
        q = select(decisions).order_by(decisions.c.id.desc())
        if case_id:
            q = q.where(decisions.c.case_id == case_id)
        with self.engine.begin() as c:
            return [_ser(dict(r._mapping)) for r in c.execute(q)]

    def log(self, actor, role, action, object_id, detail, model_version) -> None:
        with self.engine.begin() as c:
            c.execute(insert(audit), {"actor": actor, "role": role, "action": action, "object_id": object_id,
                                      "detail": detail, "model_version": model_version, "created_at": now()})

    def audit_log(self, limit=200, object_id: str | None = None) -> list[dict]:
        q = select(audit).order_by(audit.c.id.desc()).limit(limit)
        if object_id:
            q = q.where(audit.c.object_id == object_id)
        with self.engine.begin() as c:
            return [_ser(dict(r._mapping)) for r in c.execute(q)]

    # ---------------------------------------------------------------- corrections
    def override_record(self, record_id, state, content=None, reason=None) -> None:
        with self.engine.begin() as c:
            c.execute(record_overrides.delete().where(record_overrides.c.record_id == record_id))
            c.execute(insert(record_overrides), {"record_id": record_id, "state": state, "content": content,
                                                 "reason": reason, "created_at": now()})

    def record_overrides(self) -> dict:
        with self.engine.begin() as c:
            return {r.record_id: {"state": r.state, "content": r.content} for r in c.execute(select(record_overrides))}

    def clear_overrides(self, prefix: str = "") -> None:
        with self.engine.begin() as c:
            c.execute(record_overrides.delete().where(record_overrides.c.record_id.like(prefix + "%")))

    def set_kb(self, section_id, content) -> None:
        with self.engine.begin() as c:
            c.execute(kb_overrides.delete().where(kb_overrides.c.section_id == section_id))
            if content is not None:
                c.execute(insert(kb_overrides), {"section_id": section_id, "content": content, "created_at": now()})

    def kb_overrides(self) -> dict:
        with self.engine.begin() as c:
            return {r.section_id: r.content for r in c.execute(select(kb_overrides))}

    # ---------------------------------------------------------------- demo usage limits
    def take(self, day: str, key: str, limit: int) -> tuple[bool, int]:
        """Count one use of `key` today. Returns (allowed, remaining)."""
        with self.engine.begin() as c:
            r = c.execute(select(usage.c.count).where(usage.c.day == day, usage.c.key == key)).first()
            n = r[0] if r else 0
            if n >= limit:
                return False, 0
            if r:
                c.execute(update(usage).where(usage.c.day == day, usage.c.key == key).values(count=n + 1))
            else:
                c.execute(insert(usage), {"day": day, "key": key, "count": 1})
            return True, limit - n - 1

    def used(self, day: str, key: str) -> int:
        with self.engine.begin() as c:
            r = c.execute(select(usage.c.count).where(usage.c.day == day, usage.c.key == key)).first()
            return r[0] if r else 0

    # ---------------------------------------------------------------- live intake
    def add_intake(self, row: dict) -> None:
        row = {**row, "created_at": now(), "updated_at": now()}
        with self.engine.begin() as c:
            c.execute(insert(intake), row)

    def update_intake(self, intake_id: str, **values) -> None:
        values["updated_at"] = now()
        with self.engine.begin() as c:
            c.execute(update(intake).where(intake.c.id == intake_id).values(**values))

    def list_intake(self, limit: int | None = 100, include_kind: bool = False) -> list[dict]:
        q = select(intake).order_by(intake.c.created_at.desc())
        if limit:
            q = q.limit(limit)
        with self.engine.begin() as c:
            rows = [_ser(dict(r._mapping)) for r in c.execute(q)]
        if not include_kind:
            for r in rows:
                r.pop("kind", None)
                r["payload"] = {k: v for k, v in (r.get("payload") or {}).items() if not k.startswith("_") and k != "true_income"}
        return rows

    def get_intake(self, intake_id: str) -> dict | None:
        with self.engine.begin() as c:
            r = c.execute(select(intake).where(intake.c.id == intake_id)).first()
            return _ser(dict(r._mapping)) if r else None

    def intake_count(self) -> int:
        with self.engine.begin() as c:
            return c.execute(text("SELECT count(*) FROM intake")).scalar()

    def trim_intake(self, keep: int = 400) -> None:
        """Drop the oldest ordinary files. Files in a case and weekly ring files are kept for good."""
        with self.engine.begin() as c:
            ids = [r[0] for r in c.execute(
                select(intake.c.id).where(intake.c.case_id.is_(None), ~intake.c.id.like("LIVE-W%"))
                .order_by(intake.c.created_at.desc()).offset(keep))]
            if ids:
                c.execute(intake.delete().where(intake.c.id.in_(ids)))

    # ---------------------------------------------------------------- settings and live cases
    def get_setting(self, key: str):
        with self.engine.begin() as c:
            r = c.execute(select(settings.c.value).where(settings.c.key == key)).first()
            return r[0] if r else None

    def set_setting(self, key: str, value) -> None:
        with self.engine.begin() as c:
            c.execute(settings.delete().where(settings.c.key == key))
            c.execute(insert(settings), {"key": key, "value": value})

    def upsert_live_case(self, case_id: str, applications: list, shared_entities: list, risk: float) -> bool:
        """Returns True when the case is new."""
        with self.engine.begin() as c:
            have = c.execute(select(live_cases.c.case_id).where(live_cases.c.case_id == case_id)).first()
            vals = {"applications": applications, "shared_entities": shared_entities, "risk": risk, "updated_at": now()}
            if have:
                c.execute(update(live_cases).where(live_cases.c.case_id == case_id).values(**vals))
                return False
            c.execute(insert(live_cases), {"case_id": case_id, "created_at": now(), **vals})
            return True

    def list_live_cases(self) -> list[dict]:
        with self.engine.begin() as c:
            return [_ser(dict(r._mapping)) for r in c.execute(select(live_cases).order_by(live_cases.c.created_at))]

    # ---------------------------------------------------------------- demo reset
    def reset_demo(self, full: bool = False) -> None:
        """Nightly: clear visitors' actions (decisions, corrections, statuses, audit). Live files and the cases
        that formed from them are kept, so the weekly story survives. full=True also clears the live desk."""
        with self.engine.begin() as c:
            c.execute(decisions.delete())
            c.execute(record_overrides.delete())
            c.execute(kb_overrides.delete())
            c.execute(audit.delete())
            c.execute(update(case_status).values(status="new", assignee=None, updated_at=now()))
            if full:
                c.execute(intake.delete())
                c.execute(live_cases.delete())
                c.execute(case_status.delete().where(case_status.c.case_id.like("CASE-L%")))
                c.execute(settings.delete().where(settings.c.key == "campaign"))

    # ---------------------------------------------------------------- gate runs
    def save_gate_run(self, results: dict) -> int:
        with self.engine.begin() as c:
            return c.execute(insert(gate_runs).returning(gate_runs.c.id), {"created_at": now(), "results": results}).scalar_one()

    def gate_history(self) -> list[dict]:
        with self.engine.begin() as c:
            out = []
            for r in c.execute(select(gate_runs).order_by(gate_runs.c.id)):
                res = r.results or {}
                out.append({"id": r.id, "created_at": r.created_at.isoformat(), "gate_version": res.get("gate_version"),
                            "options": {m: {k: o.get(k) for k in ("decision", "accuracy", "refusal_rate", "accuracy_by_type")}
                                        for m, o in (res.get("options") or {}).items()}})
            return out

    def latest_gate_run(self) -> dict | None:
        with self.engine.begin() as c:
            r = c.execute(select(gate_runs).order_by(gate_runs.c.id.desc()).limit(1)).first()
            if not r:
                return None
            res = dict(r.results)
            res["started_at"] = res.pop("created_at", None)
            return {"id": r.id, "created_at": r.created_at.isoformat(), **res}


def _ser(d: dict) -> dict:
    return {k: (v.isoformat() if isinstance(v, datetime) else v) for k, v in d.items()}
