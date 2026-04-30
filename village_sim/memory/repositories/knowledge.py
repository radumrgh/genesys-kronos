from __future__ import annotations

import json
import sqlite3
from typing import Any

from village_sim.memory.models import (
    BeliefRecord,
    RelationshipRecord,
    RuleCandidateRecord,
    RuleRecord,
)
from village_sim.memory.repositories.base import BaseRepository


class KnowledgeRepository(BaseRepository):
    def __init__(self, connection: sqlite3.Connection) -> None:
        super().__init__(connection)
        self._beliefs_cache: dict[str, dict[tuple[str, str, str], BeliefRecord]] = {}
        self._rules_cache: dict[str, list[RuleRecord]] = {}

    def clear_caches(self) -> None:
        self._beliefs_cache.clear()
        self._rules_cache.clear()

    @staticmethod
    def _belief_sort_key(belief: BeliefRecord) -> tuple[float, int, int]:
        belief_id = belief.belief_id if belief.belief_id is not None else -1
        return (belief.confidence, belief.updated_at, belief_id)

    def _store_belief_cache(
        self,
        agent_id: str,
        beliefs: dict[tuple[str, str, str], BeliefRecord],
    ) -> dict[tuple[str, str, str], BeliefRecord]:
        self._beliefs_cache[agent_id] = beliefs
        return beliefs

    def _upsert_cached_belief(self, belief: BeliefRecord) -> None:
        cached = self._beliefs_cache.get(belief.agent_id)
        if cached is None:
            return
        cached[(belief.subject, belief.predicate, belief.object)] = belief

    def _delete_cached_belief(
        self,
        belief_id: int,
        agent_id: str | None = None,
        belief_key: tuple[str, str, str] | None = None,
    ) -> None:
        candidate_agents = (
            [agent_id] if agent_id is not None else list(self._beliefs_cache.keys())
        )
        for cached_agent_id in candidate_agents:
            cached = self._beliefs_cache.get(cached_agent_id)
            if cached is None:
                continue
            if belief_key is not None and belief_key in cached:
                cached.pop(belief_key, None)
                continue
            for key, belief in list(cached.items()):
                if belief.belief_id == belief_id:
                    cached.pop(key, None)
                    break

    @staticmethod
    def _rule_sort_key(rule: RuleRecord) -> tuple[int, int, float, float, int, int]:
        return (
            1 if rule.status == "active" else 0,
            rule.priority,
            rule.specificity_score,
            rule.confidence,
            rule.usage_count,
            rule.last_validated_at,
        )

    def _store_rule_cache(
        self, agent_id: str, rules: list[RuleRecord]
    ) -> list[RuleRecord]:
        ordered = sorted(rules, key=self._rule_sort_key, reverse=True)
        self._rules_cache[agent_id] = ordered
        return ordered

    def _upsert_cached_rule(self, rule: RuleRecord) -> None:
        if rule.agent_id not in self._rules_cache:
            return
        cached_rules = [
            cached
            for cached in self._rules_cache[rule.agent_id]
            if cached.rule_text != rule.rule_text
        ]
        cached_rules.append(rule)
        self._store_rule_cache(rule.agent_id, cached_rules)

    # --- Relationships ---
    def upsert_relationship(
        self,
        agent_id: str,
        target_id: str,
        trust: float,
        familiarity: float,
        resentment: float,
        attachment: float,
        updated_tick: int,
        commit: bool = True,
    ) -> RelationshipRecord:
        self.connection.execute(
            """
            INSERT INTO relationships (
                agent_id, target_id, trust, familiarity, resentment, attachment, updated_tick
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(agent_id, target_id)
            DO UPDATE SET
                trust = excluded.trust,
                familiarity = excluded.familiarity,
                resentment = excluded.resentment,
                attachment = excluded.attachment,
                updated_tick = excluded.updated_tick
            """,
            (
                agent_id,
                target_id,
                trust,
                familiarity,
                resentment,
                attachment,
                updated_tick,
            ),
        )
        if commit:
            self.connection.commit()
        return RelationshipRecord(
            agent_id=agent_id,
            target_id=target_id,
            trust=trust,
            familiarity=familiarity,
            resentment=resentment,
            attachment=attachment,
            updated_tick=updated_tick,
        )

    def load_relationships(self, agent_id: str) -> dict[str, RelationshipRecord]:
        rows = self.connection.execute(
            """
            SELECT * FROM relationships
            WHERE agent_id = ?
            """,
            (agent_id,),
        ).fetchall()
        return {
            row["target_id"]: RelationshipRecord(
                agent_id=row["agent_id"],
                target_id=row["target_id"],
                trust=float(row["trust"]),
                familiarity=float(row["familiarity"]),
                resentment=float(row["resentment"]),
                attachment=float(row["attachment"]),
                updated_tick=int(row["updated_tick"]),
            )
            for row in rows
        }

    # --- Beliefs ---
    def find_belief(
        self,
        agent_id: str,
        subject: str,
        predicate: str,
        object_value: str,
    ) -> BeliefRecord | None:
        cached = self._beliefs_cache.get(agent_id)
        if cached is not None:
            return cached.get((subject, predicate, object_value))
        row = self.connection.execute(
            """
            SELECT * FROM beliefs
            WHERE agent_id = ? AND subject = ? AND predicate = ? AND "object" = ?
            """,
            (agent_id, subject, predicate, object_value),
        ).fetchone()
        if row is None:
            return None
        return self._row_to_belief(row)

    def upsert_belief(
        self,
        agent_id: str,
        subject: str,
        predicate: str,
        object_value: str,
        confidence: float,
        source_type: str,
        updated_at: int,
        source_agent_id: str | None = None,
        evidence_increment: int = 1,
        commit: bool = True,
    ) -> BeliefRecord:
        existing = self.find_belief(agent_id, subject, predicate, object_value)
        if existing is None:
            cursor = self.connection.execute(
                """
                INSERT INTO beliefs (
                    agent_id, subject, predicate, "object", confidence,
                    source_type, source_agent_id, created_at, updated_at, evidence_count
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    agent_id,
                    subject,
                    predicate,
                    object_value,
                    confidence,
                    source_type,
                    source_agent_id,
                    updated_at,
                    updated_at,
                    max(1, evidence_increment),
                ),
            )
            if commit:
                self.connection.commit()
            record = BeliefRecord(
                belief_id=int(cursor.lastrowid),
                agent_id=agent_id,
                subject=subject,
                predicate=predicate,
                object=object_value,
                confidence=confidence,
                source_type=source_type,
                source_agent_id=source_agent_id,
                created_at=updated_at,
                updated_at=updated_at,
                evidence_count=max(1, evidence_increment),
            )
            self._upsert_cached_belief(record)
            return record

        new_confidence = (
            max(existing.confidence, confidence)
            if source_type == existing.source_type
            else (existing.confidence + confidence) / 2
        )
        new_evidence_count = existing.evidence_count + max(1, evidence_increment)
        self.connection.execute(
            """
            UPDATE beliefs
            SET confidence = ?, source_type = ?, source_agent_id = ?, updated_at = ?, evidence_count = ?
            WHERE belief_id = ?
            """,
            (
                new_confidence,
                source_type,
                source_agent_id,
                updated_at,
                new_evidence_count,
                existing.belief_id,
            ),
        )
        if commit:
            self.connection.commit()
        record = BeliefRecord(
            belief_id=existing.belief_id,
            agent_id=agent_id,
            subject=subject,
            predicate=predicate,
            object=object_value,
            confidence=new_confidence,
            source_type=source_type,
            source_agent_id=source_agent_id,
            created_at=existing.created_at,
            updated_at=updated_at,
            evidence_count=new_evidence_count,
        )
        self._upsert_cached_belief(record)
        return record

    def load_beliefs(self, agent_id: str) -> dict[tuple[str, str, str], BeliefRecord]:
        cached = self._beliefs_cache.get(agent_id)
        if cached is not None:
            return cached
        rows = self.connection.execute(
            """
            SELECT * FROM beliefs
            WHERE agent_id = ?
            ORDER BY confidence DESC, updated_at DESC
            """,
            (agent_id,),
        ).fetchall()
        beliefs: dict[tuple[str, str, str], BeliefRecord] = {}
        for row in rows:
            record = self._row_to_belief(row)
            beliefs[(record.subject, record.predicate, record.object)] = record
        return self._store_belief_cache(agent_id, beliefs)

    def list_beliefs(
        self,
        agent_id: str,
        subject: str | None = None,
        predicate: str | None = None,
        source_type: str | None = None,
    ) -> list[BeliefRecord]:
        beliefs = self.load_beliefs(agent_id).values()
        filtered = [
            belief
            for belief in beliefs
            if (subject is None or belief.subject == subject)
            and (predicate is None or belief.predicate == predicate)
            and (source_type is None or belief.source_type == source_type)
        ]
        return sorted(filtered, key=self._belief_sort_key, reverse=True)

    def save_belief(self, record: BeliefRecord, commit: bool = True) -> BeliefRecord:
        if record.belief_id is None:
            raise ValueError("save_belief requires a persistent belief_id")
        self.connection.execute(
            """
            UPDATE beliefs
            SET confidence = ?, source_type = ?, source_agent_id = ?,
                created_at = ?, updated_at = ?, evidence_count = ?
            WHERE belief_id = ?
            """,
            (
                record.confidence,
                record.source_type,
                record.source_agent_id,
                record.created_at,
                record.updated_at,
                record.evidence_count,
                record.belief_id,
            ),
        )
        if commit:
            self.connection.commit()
        self._upsert_cached_belief(record)
        return record

    def delete_belief(self, belief_id: int, commit: bool = True) -> None:
        self.connection.execute("DELETE FROM beliefs WHERE belief_id = ?", (belief_id,))
        if commit:
            self.connection.commit()
        self._delete_cached_belief(belief_id)

    # --- Rules ---
    def upsert_rule(
        self,
        agent_id: str,
        rule_text: str,
        condition_json: dict[str, Any],
        effect_json: dict[str, Any],
        confidence: float,
        last_validated_at: int,
        usage_increment: int = 0,
        tested_increment: int = 0,
        success_increment: int = 0,
        failure_increment: int = 0,
        last_used_at: int | None = None,
        status: str = "candidate",
        supporting_evidence_increment: int = 0,
        contradicting_evidence_increment: int = 0,
        append_failure_context: dict[str, Any] | None = None,
        priority: int | None = None,
        specificity_score: float = 0.0,
        origin_type: str | None = None,
        parent_rule_id: int | None = None,
        last_success_at: int | None = None,
        last_failure_at: int | None = None,
        commit: bool = True,
    ) -> RuleRecord:
        row = self.connection.execute(
            """
            SELECT * FROM rules
            WHERE agent_id = ? AND rule_text = ?
            """,
            (agent_id, rule_text),
        ).fetchone()

        if row is None:
            failure_contexts = (
                [append_failure_context] if append_failure_context is not None else []
            )
            cursor = self.connection.execute(
                """
                INSERT INTO rules (
                    agent_id, rule_text, condition_json, effect_json,
                    confidence, usage_count, last_validated_at,
                    tested_count, success_count, failure_count,
                    last_used_at, status, supporting_evidence_count,
                    contradicting_evidence_count, failure_contexts_json,
                    priority, specificity_score, origin_type, parent_rule_id,
                    last_success_at, last_failure_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    agent_id,
                    rule_text,
                    json.dumps(condition_json),
                    json.dumps(effect_json),
                    confidence,
                    max(0, usage_increment),
                    last_validated_at,
                    max(0, tested_increment),
                    max(0, success_increment),
                    max(0, failure_increment),
                    last_used_at,
                    status,
                    max(0, supporting_evidence_increment),
                    max(0, contradicting_evidence_increment),
                    json.dumps(failure_contexts),
                    priority if priority is not None else 0,
                    specificity_score,
                    origin_type if origin_type is not None else "reflection",
                    parent_rule_id,
                    last_success_at,
                    last_failure_at,
                ),
            )
            if commit:
                self.connection.commit()
            record = RuleRecord(
                rule_id=int(cursor.lastrowid),
                agent_id=agent_id,
                rule_text=rule_text,
                condition_json=condition_json,
                effect_json=effect_json,
                confidence=confidence,
                usage_count=max(0, usage_increment),
                last_validated_at=last_validated_at,
                tested_count=max(0, tested_increment),
                success_count=max(0, success_increment),
                failure_count=max(0, failure_increment),
                last_used_at=last_used_at,
                status=status,
                supporting_evidence_count=max(0, supporting_evidence_increment),
                contradicting_evidence_count=max(0, contradicting_evidence_increment),
                failure_contexts_json=failure_contexts,
                priority=priority if priority is not None else 0,
                specificity_score=specificity_score,
                origin_type=origin_type if origin_type is not None else "reflection",
                parent_rule_id=parent_rule_id,
                last_success_at=last_success_at,
                last_failure_at=last_failure_at,
            )
            self._upsert_cached_rule(record)
            return record

        usage_count = int(row["usage_count"]) + max(0, usage_increment)
        tested_count = int(row["tested_count"]) + max(0, tested_increment)
        success_count = int(row["success_count"]) + max(0, success_increment)
        failure_count = int(row["failure_count"]) + max(0, failure_increment)
        supporting_evidence_count = int(row["supporting_evidence_count"]) + max(
            0, supporting_evidence_increment
        )
        contradicting_evidence_count = int(row["contradicting_evidence_count"]) + max(
            0, contradicting_evidence_increment
        )
        failure_contexts = json.loads(row["failure_contexts_json"] or "[]")
        if append_failure_context is not None:
            failure_contexts.append(append_failure_context)
            failure_contexts = failure_contexts[-8:]
        self.connection.execute(
            """
            UPDATE rules
            SET condition_json = ?, effect_json = ?, confidence = ?, usage_count = ?, last_validated_at = ?,
                tested_count = ?, success_count = ?, failure_count = ?, last_used_at = ?, status = ?,
                supporting_evidence_count = ?, contradicting_evidence_count = ?, failure_contexts_json = ?,
                priority = ?, specificity_score = ?, origin_type = ?, parent_rule_id = ?,
                last_success_at = ?, last_failure_at = ?
            WHERE agent_id = ? AND rule_text = ?
            """,
            (
                json.dumps(condition_json),
                json.dumps(effect_json),
                confidence,
                usage_count,
                last_validated_at,
                tested_count,
                success_count,
                failure_count,
                last_used_at if last_used_at is not None else row["last_used_at"],
                status,
                supporting_evidence_count,
                contradicting_evidence_count,
                json.dumps(failure_contexts),
                priority if priority is not None else int(row["priority"]),
                specificity_score
                if specificity_score != 0.0
                else float(row["specificity_score"]),
                origin_type if origin_type is not None else str(row["origin_type"]),
                parent_rule_id if parent_rule_id is not None else row["parent_rule_id"],
                last_success_at
                if last_success_at is not None
                else row["last_success_at"],
                last_failure_at
                if last_failure_at is not None
                else row["last_failure_at"],
                agent_id,
                rule_text,
            ),
        )
        if commit:
            self.connection.commit()
        record = RuleRecord(
            rule_id=int(row["rule_id"]),
            agent_id=agent_id,
            rule_text=rule_text,
            condition_json=condition_json,
            effect_json=effect_json,
            confidence=confidence,
            usage_count=usage_count,
            last_validated_at=last_validated_at,
            tested_count=tested_count,
            success_count=success_count,
            failure_count=failure_count,
            last_used_at=last_used_at
            if last_used_at is not None
            else row["last_used_at"],
            status=status,
            supporting_evidence_count=supporting_evidence_count,
            contradicting_evidence_count=contradicting_evidence_count,
            failure_contexts_json=failure_contexts,
            priority=priority if priority is not None else int(row["priority"]),
            specificity_score=specificity_score
            if specificity_score != 0.0
            else float(row["specificity_score"]),
            origin_type=origin_type
            if origin_type is not None
            else str(row["origin_type"]),
            parent_rule_id=parent_rule_id
            if parent_rule_id is not None
            else row["parent_rule_id"],
            last_success_at=last_success_at
            if last_success_at is not None
            else row["last_success_at"],
            last_failure_at=last_failure_at
            if last_failure_at is not None
            else row["last_failure_at"],
        )
        self._upsert_cached_rule(record)
        return record

    def save_rule(self, rule: RuleRecord, commit: bool = True) -> None:
        self.connection.execute(
            """
            UPDATE rules
            SET confidence = ?, status = ?, priority = ?, usage_count = ?, success_count = ?, failure_count = ?, last_validated_at = ?
            WHERE rule_id = ?
            """,
            (
                rule.confidence,
                rule.status,
                rule.priority,
                rule.usage_count,
                rule.success_count,
                rule.failure_count,
                rule.last_validated_at,
                rule.rule_id,
            ),
        )
        if commit:
            self.connection.commit()
        self._upsert_cached_rule(rule)

    def delete_rule(self, rule_id: int, commit: bool = True) -> None:
        self.connection.execute("DELETE FROM rules WHERE rule_id = ?", (rule_id,))
        if commit:
            self.connection.commit()
        for agent_id, cached_rules in list(self._rules_cache.items()):
            filtered = [rule for rule in cached_rules if rule.rule_id != rule_id]
            if len(filtered) != len(cached_rules):
                self._rules_cache[agent_id] = filtered

    def list_rules(self, agent_id: str, limit: int = 10) -> list[RuleRecord]:
        cached = self._rules_cache.get(agent_id)
        if cached is not None:
            return cached[:limit]

        rows = self.connection.execute(
            """
            SELECT * FROM rules
            WHERE agent_id = ?
            ORDER BY status = 'active' DESC, priority DESC, specificity_score DESC, confidence DESC, usage_count DESC, last_validated_at DESC
            """,
            (agent_id,),
        ).fetchall()
        return self._store_rule_cache(
            agent_id, [self._row_to_rule(row) for row in rows]
        )[:limit]

    # --- Rule Candidates ---
    def upsert_rule_candidate(
        self,
        agent_id: str,
        candidate_key: str,
        rule_text: str,
        condition_json: dict[str, Any],
        effect_json: dict[str, Any],
        confidence: float,
        origin_type: str,
        updated_at: int,
        support_increment: int = 1,
        status: str = "candidate",
        commit: bool = True,
    ) -> RuleCandidateRecord:
        row = self.connection.execute(
            """
            SELECT * FROM rule_candidates
            WHERE agent_id = ? AND candidate_key = ?
            """,
            (agent_id, candidate_key),
        ).fetchone()

        if row is None:
            cursor = self.connection.execute(
                """
                INSERT INTO rule_candidates (
                    agent_id, candidate_key, rule_text, condition_json, effect_json,
                    confidence, origin_type, support_count, status, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    agent_id,
                    candidate_key,
                    rule_text,
                    json.dumps(condition_json),
                    json.dumps(effect_json),
                    confidence,
                    origin_type,
                    max(1, support_increment),
                    status,
                    updated_at,
                    updated_at,
                ),
            )
            if commit:
                self.connection.commit()
            return RuleCandidateRecord(
                candidate_id=int(cursor.lastrowid),
                agent_id=agent_id,
                candidate_key=candidate_key,
                rule_text=rule_text,
                condition_json=condition_json,
                effect_json=effect_json,
                confidence=confidence,
                origin_type=origin_type,
                support_count=max(1, support_increment),
                status=status,
                created_at=updated_at,
                updated_at=updated_at,
            )

        support_count = int(row["support_count"]) + max(1, support_increment)
        merged_confidence = max(float(row["confidence"]), confidence)
        self.connection.execute(
            """
            UPDATE rule_candidates
            SET rule_text = ?, condition_json = ?, effect_json = ?, confidence = ?, origin_type = ?,
                support_count = ?, status = ?, updated_at = ?
            WHERE candidate_id = ?
            """,
            (
                rule_text,
                json.dumps(condition_json),
                json.dumps(effect_json),
                merged_confidence,
                origin_type,
                support_count,
                status,
                updated_at,
                row["candidate_id"],
            ),
        )
        if commit:
            self.connection.commit()
        return RuleCandidateRecord(
            candidate_id=int(row["candidate_id"]),
            agent_id=agent_id,
            candidate_key=candidate_key,
            rule_text=rule_text,
            condition_json=condition_json,
            effect_json=effect_json,
            confidence=merged_confidence,
            origin_type=origin_type,
            support_count=support_count,
            status=status,
            created_at=int(row["created_at"]),
            updated_at=updated_at,
        )

    def list_rule_candidates(
        self, agent_id: str, limit: int = 20
    ) -> list[RuleCandidateRecord]:
        rows = self.connection.execute(
            """
            SELECT * FROM rule_candidates
            WHERE agent_id = ?
            ORDER BY support_count DESC, confidence DESC, updated_at DESC
            LIMIT ?
            """,
            (agent_id, limit),
        ).fetchall()
        return [self._row_to_rule_candidate(row) for row in rows]

    # --- Row conversion Helpers ---
    @staticmethod
    def _row_to_belief(row: sqlite3.Row) -> BeliefRecord:
        return BeliefRecord(
            belief_id=int(row["belief_id"]),
            agent_id=str(row["agent_id"]),
            subject=str(row["subject"]),
            predicate=str(row["predicate"]),
            object=str(row["object"]),
            confidence=float(row["confidence"]),
            source_type=str(row["source_type"]),
            source_agent_id=row["source_agent_id"],
            created_at=int(row["created_at"]),
            updated_at=int(row["updated_at"]),
            evidence_count=int(row["evidence_count"]),
        )

    @staticmethod
    def _row_to_rule(row: sqlite3.Row) -> RuleRecord:
        return RuleRecord(
            rule_id=int(row["rule_id"]),
            agent_id=str(row["agent_id"]),
            rule_text=str(row["rule_text"]),
            condition_json=json.loads(row["condition_json"]),
            effect_json=json.loads(row["effect_json"]),
            confidence=float(row["confidence"]),
            usage_count=int(row["usage_count"]),
            last_validated_at=int(row["last_validated_at"]),
            tested_count=int(row["tested_count"]),
            success_count=int(row["success_count"]),
            failure_count=int(row["failure_count"]),
            last_used_at=int(row["last_used_at"])
            if row["last_used_at"] is not None
            else None,
            status=str(row["status"]),
            supporting_evidence_count=int(row["supporting_evidence_count"]),
            contradicting_evidence_count=int(row["contradicting_evidence_count"]),
            failure_contexts_json=json.loads(row["failure_contexts_json"] or "[]"),
            priority=int(row["priority"]),
            specificity_score=float(row["specificity_score"]),
            origin_type=str(row["origin_type"]),
            parent_rule_id=int(row["parent_rule_id"])
            if row["parent_rule_id"] is not None
            else None,
            last_success_at=int(row["last_success_at"])
            if row["last_success_at"] is not None
            else None,
            last_failure_at=int(row["last_failure_at"])
            if row["last_failure_at"] is not None
            else None,
        )

    @staticmethod
    def _row_to_rule_candidate(row: sqlite3.Row) -> RuleCandidateRecord:
        return RuleCandidateRecord(
            candidate_id=int(row["candidate_id"]),
            agent_id=str(row["agent_id"]),
            candidate_key=str(row["candidate_key"]),
            rule_text=str(row["rule_text"]),
            condition_json=json.loads(row["condition_json"]),
            effect_json=json.loads(row["effect_json"]),
            confidence=float(row["confidence"]),
            origin_type=str(row["origin_type"]),
            support_count=int(row["support_count"]),
            status=str(row["status"]),
            created_at=int(row["created_at"]),
            updated_at=int(row["updated_at"]),
        )
