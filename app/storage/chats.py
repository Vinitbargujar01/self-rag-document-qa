"""The chat store (Phase 5, D-064): conversations and their turns in SQLite.

Every read and write takes the owner id and filters by it (rule 20): another owner's
conversation, or a collection that is not the owner's, is reported as not found. Chats stay
when a document is deleted (D-014) only at this store's level; the app's delete removes the
answers that cite the document, with their questions (`remove_answers_citing`, Phase 8, D-075).
A citation to a document that is gone is still marked `deleted` at read time, quote left out.
"""

from __future__ import annotations

import json
import re
import sqlite3
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

from app.storage.db import Database, dumps, now

DocumentExists = Callable[[str, str], bool]  # (owner_id, document_id) -> still in the index?


class ConversationNotFoundError(LookupError):
    """Unknown conversation or collection, or one that belongs to another owner."""


@dataclass(frozen=True)
class Turn:
    role: Literal["user", "assistant"]
    content: str
    standalone_question: str | None = None
    answer_kind: str | None = None  # verified | partial | not_found | None (chat)
    confidence: str | None = None
    citations: list[dict] = field(default_factory=list)
    trace: list[dict] = field(default_factory=list)
    id: str | None = None  # the stored message's id (Phase 8, D-075); None before it is stored
    feedback: str | None = None  # "up" | "down" | None, set on assistant answers


class ChatStore:
    def __init__(self, db: Database, document_exists: DocumentExists | None = None) -> None:
        self.db = db
        self._document_exists = document_exists or self._in_documents_table

    def _in_documents_table(self, owner_id: str, document_id: str) -> bool:
        row = self.db.one(
            "SELECT 1 FROM documents WHERE id = ? AND owner_id = ?", (document_id, owner_id)
        )
        return row is not None

    # ------------------------------------------------------------------ conversations
    def create_conversation(self, owner_id: str, collection_id: str, title: str) -> str:
        conv = uuid.uuid4().hex
        with self.db.tx() as con:
            owned = con.execute(
                "SELECT 1 FROM collections WHERE id = ? AND owner_id = ?",
                (collection_id, owner_id),
            ).fetchone()
            if owned is None:
                raise ConversationNotFoundError("collection not found")
            t = now()
            con.execute(
                "INSERT INTO conversations (id, owner_id, collection_id, title, created_at,"
                " updated_at) VALUES (?, ?, ?, ?, ?, ?)",
                (conv, owner_id, collection_id, title, t, t),
            )
        return conv

    def list_conversations(self, owner_id: str, collection_id: str) -> list[dict]:
        rows = self.db.query(
            "SELECT * FROM conversations WHERE owner_id = ? AND collection_id = ?"
            " ORDER BY updated_at DESC, rowid DESC",
            (owner_id, collection_id),
        )
        return [dict(r) for r in rows]

    def conversation(self, owner_id: str, conversation_id: str) -> dict:
        row = self.db.one(
            "SELECT * FROM conversations WHERE id = ? AND owner_id = ?",
            (conversation_id, owner_id),
        )
        if row is None:
            raise ConversationNotFoundError("conversation not found")
        return dict(row)

    # -------------------------------------------------------------------------- turns
    def add_turn(self, owner_id: str, conversation_id: str, turn: Turn) -> int:
        return self._add(owner_id, conversation_id, [turn])[0]

    def add_exchange(
        self, owner_id: str, conversation_id: str, user_turn: Turn, assistant_turn: Turn
    ) -> tuple[int, int]:
        """Both turns in one transaction: either both are stored or neither is."""
        user_seq, assistant_seq = self._add(owner_id, conversation_id, [user_turn, assistant_turn])
        return user_seq, assistant_seq

    def add_exchange_if_sources_exist(
        self, owner_id: str, conversation_id: str, user_turn: Turn, assistant_turn: Turn
    ) -> tuple[int, int] | None:
        """Like add_exchange, but stores nothing and returns None when the answer cites a
        document that no longer exists. The check and the insert are one transaction, so a
        delete cannot slip in between them (D-076)."""
        seqs = self._add(owner_id, conversation_id, [user_turn, assistant_turn], check_sources=True)
        return None if seqs is None else (seqs[0], seqs[1])

    def _add(
        self, owner_id: str, conversation_id: str, turns: list[Turn], check_sources: bool = False
    ) -> list[int] | None:
        with self.db.tx() as con:
            if not self._owns(con, owner_id, conversation_id):
                raise ConversationNotFoundError("conversation not found")
            if check_sources and any(
                self.cites_missing_document(owner_id, t.citations or []) for t in turns
            ):
                return None
            last = con.execute(
                "SELECT COALESCE(MAX(seq), 0) FROM messages WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()[0]
            t = now()
            seqs = []
            for i, turn in enumerate(turns, start=last + 1):
                con.execute(
                    "INSERT INTO messages (id, conversation_id, owner_id, seq, role, content,"
                    " standalone_question, answer_kind, confidence, citations_json, trace_json,"
                    " created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        uuid.uuid4().hex, conversation_id, owner_id, i, turn.role, turn.content,
                        turn.standalone_question, turn.answer_kind, turn.confidence,
                        dumps(turn.citations), dumps(turn.trace), t,
                    ),
                )  # fmt: skip
                seqs.append(i)
            con.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?", (t, conversation_id)
            )
        return seqs

    @staticmethod
    def _owns(con: sqlite3.Connection, owner_id: str, conversation_id: str) -> bool:
        row = con.execute(
            "SELECT 1 FROM conversations WHERE id = ? AND owner_id = ?",
            (conversation_id, owner_id),
        ).fetchone()
        return row is not None

    def turns(self, owner_id: str, conversation_id: str) -> list[Turn]:
        self.conversation(owner_id, conversation_id)  # refuses another owner's
        rows = self.db.query(
            "SELECT * FROM messages WHERE conversation_id = ? AND owner_id = ? ORDER BY seq",
            (conversation_id, owner_id),
        )
        return [
            Turn(
                role=r["role"],
                content=r["content"],
                standalone_question=r["standalone_question"],
                answer_kind=r["answer_kind"],
                confidence=r["confidence"],
                citations=[
                    self._read_citation(owner_id, c) for c in json.loads(r["citations_json"])
                ],
                trace=json.loads(r["trace_json"]),
                id=r["id"],
                feedback=r["feedback"],
            )
            for r in rows
        ]

    def message_id(self, owner_id: str, conversation_id: str, seq: int) -> str | None:
        """The id of one stored message of this owner's conversation (None if there is none)."""
        row = self.db.one(
            "SELECT id FROM messages WHERE conversation_id = ? AND seq = ? AND owner_id = ?",
            (conversation_id, seq, owner_id),
        )
        return row["id"] if row else None

    def set_feedback(
        self, owner_id: str, message_id: str, value: Literal["up", "down"] | None
    ) -> None:
        """A thumbs up or down on an assistant answer, or None to clear it (Phase 8, D-075). It
        sits on the answer's own row, next to its trace. An unknown message, a user message and
        another owner's message are all reported as not found (rule 20)."""
        if value not in ("up", "down", None):
            raise ValueError(f"feedback must be 'up', 'down' or None, not {value!r}")
        with self.db.tx() as con:
            row = con.execute(
                "SELECT 1 FROM messages WHERE id = ? AND owner_id = ? AND role = 'assistant'",
                (message_id, owner_id),
            ).fetchone()
            if row is None:
                raise ConversationNotFoundError("message not found")
            con.execute("UPDATE messages SET feedback = ? WHERE id = ?", (value, message_id))

    def remove_answers_citing(self, owner_id: str, document_id: str) -> int:
        """Delete every assistant answer that cites the document, with the user question just
        before it, in one transaction (D-075, rule 21). Each conversation counts what it lost
        in `removed_answers`, so the UI can say so. Only this owner's messages are looked at.
        Returns the number of answers removed."""
        removed_by_conversation: dict[str, int] = {}
        with self.db.tx() as con:
            rows = con.execute(
                "SELECT id, conversation_id, seq, citations_json FROM messages"
                " WHERE owner_id = ? AND role = 'assistant' AND citations_json LIKE ?",
                (owner_id, f"%{document_id}%"),
            ).fetchall()
            for row in rows:  # the LIKE only narrows; the exact check reads the citations
                cited = json.loads(row["citations_json"])
                if not any(c.get("document_id") == document_id for c in cited):
                    continue
                question = con.execute(
                    "SELECT id, role FROM messages WHERE conversation_id = ? AND seq < ?"
                    " ORDER BY seq DESC LIMIT 1",
                    (row["conversation_id"], row["seq"]),
                ).fetchone()
                if question is not None and question["role"] == "user":
                    con.execute("DELETE FROM messages WHERE id = ?", (question["id"],))
                con.execute("DELETE FROM messages WHERE id = ?", (row["id"],))
                removed_by_conversation[row["conversation_id"]] = (
                    removed_by_conversation.get(row["conversation_id"], 0) + 1
                )
            for conversation_id, count in removed_by_conversation.items():
                con.execute(
                    "UPDATE conversations SET removed_answers = removed_answers + ? WHERE id = ?",
                    (count, conversation_id),
                )
        return sum(removed_by_conversation.values())

    def scrub_file_name(self, owner_id: str, collection_id: str, file_name: str) -> None:
        """After a document is deleted: its file name no longer stays in this collection's
        conversation titles, rewritten (standalone) questions, the app's own answers or stored
        traces, in any letter case (D-076, D-079, rule 21). The user's own words are not changed."""
        # whole names only: deleting report.pdf leaves annual_report.pdf alone (D-079)
        pattern = re.compile(rf"(?<![\w.-]){re.escape(file_name)}(?![\w-])(?!\.\w)", re.IGNORECASE)

        def scrub(value):  # every string inside a stored trace
            if isinstance(value, str):
                return pattern.sub("a deleted file", value)
            if isinstance(value, list):
                return [scrub(v) for v in value]
            if isinstance(value, dict):
                return {k: scrub(v) for k, v in value.items()}
            return value

        with self.db.tx() as con:
            for row in con.execute(
                "SELECT id, title FROM conversations WHERE owner_id = ? AND collection_id = ?",
                (owner_id, collection_id),
            ).fetchall():
                new = pattern.sub("a deleted file", row["title"] or "")
                if new != row["title"]:
                    con.execute("UPDATE conversations SET title = ? WHERE id = ?", (new, row["id"]))
            for row in con.execute(
                "SELECT m.id, m.standalone_question FROM messages m JOIN conversations c"
                " ON c.id = m.conversation_id WHERE m.owner_id = ? AND c.collection_id = ?"
                " AND m.standalone_question IS NOT NULL",
                (owner_id, collection_id),
            ).fetchall():
                new = pattern.sub("a deleted file", row["standalone_question"])
                if new != row["standalone_question"]:
                    con.execute(
                        "UPDATE messages SET standalone_question = ? WHERE id = ?",
                        (new, row["id"]),
                    )
            for row in con.execute(
                "SELECT m.id, m.content, m.trace_json FROM messages m JOIN conversations c"
                " ON c.id = m.conversation_id WHERE m.owner_id = ? AND c.collection_id = ?"
                " AND m.role = 'assistant'",
                (owner_id, collection_id),
            ).fetchall():
                content = pattern.sub("a deleted file", row["content"])
                trace = dumps(scrub(json.loads(row["trace_json"])))
                if content != row["content"] or trace != row["trace_json"]:
                    con.execute(
                        "UPDATE messages SET content = ?, trace_json = ? WHERE id = ?",
                        (content, trace, row["id"]),
                    )

    def cites_missing_document(self, owner_id: str, citations: list[dict]) -> bool:
        """True when any citation names a document of this owner that no longer exists."""
        return any(
            c.get("document_id") is not None
            and not self._document_exists(owner_id, c["document_id"])
            for c in citations
        )

    def note_removed(self, owner_id: str, conversation_id: str, count: int = 1) -> None:
        """Counts answers that were dropped before they were stored (shown by the UI)."""
        with self.db.tx() as con:
            con.execute(
                "UPDATE conversations SET removed_answers = removed_answers + ?"
                " WHERE id = ? AND owner_id = ?",
                (count, conversation_id, owner_id),
            )

    def _read_citation(self, owner_id: str, citation: dict) -> dict:
        doc = citation.get("document_id")
        if doc is not None and not self._document_exists(owner_id, doc):
            return {**citation, "quote": "", "deleted": True}
        return {**citation, "deleted": False}


# ------------------------------------------------------------------ history window

HISTORY_KINDS = ("verified", "partial")  # answers that may enter the history (D-064)


def _cut(text: str, max_chars: int) -> str:
    """At most max_chars characters at a word boundary, then "..."; a first word longer than
    max_chars is hard-cut, so the result is never empty."""
    if len(text) <= max_chars:
        return text
    head = text[:max_chars]
    if text[max_chars] != " ":  # mid-word: back up to the last space, if any
        head = head.rsplit(" ", 1)[0]
    return head.rstrip() + "..."


def history_window(
    turns: list[Turn], *, max_exchanges: int, max_chars: int
) -> list[tuple[str, str]]:
    """The turns the condense step may see (D-064): the last max_exchanges user turns, each
    with the assistant turn that follows it when that answer was verified or partial (its
    whole stored answer); not-found and chat answers are left out (rules 3, 9)."""
    starts = [i for i, t in enumerate(turns) if t.role == "user"][-max_exchanges:]
    out: list[tuple[str, str]] = []
    for i in starts:
        out.append(("user", _cut(turns[i].content, max_chars)))
        nxt = turns[i + 1] if i + 1 < len(turns) else None
        if nxt is not None and nxt.role == "assistant" and nxt.answer_kind in HISTORY_KINDS:
            out.append(("assistant", _cut(nxt.content, max_chars)))
    return out
