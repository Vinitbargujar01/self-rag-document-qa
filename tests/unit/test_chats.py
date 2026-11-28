"""Phase 5 Task 1: the chat store (D-064). Conversations and their turns in SQLite."""

from __future__ import annotations

import sqlite3

import pytest

from app.storage.chats import ChatStore, Turn
from app.storage.db import Database


def add_collection(db: Database, owner: str, cid: str) -> str:
    with db.tx() as con:
        con.execute(
            "INSERT INTO collections (id, owner_id, name, embedding_model, chunk_target_tokens,"
            " chunk_max_tokens, chunk_overlap_ratio, pipeline_version, created_at)"
            " VALUES (?, ?, ?, 'm', 400, 480, 0.12, 'p', 0)",
            (cid, owner, f"name-{cid}"),
        )
    return cid


@pytest.fixture
def store(tmp_path) -> ChatStore:
    db = Database(tmp_path / "app.sqlite")
    add_collection(db, "u1", "c1")
    add_collection(db, "u1", "c2")
    return ChatStore(db)


ASSISTANT = Turn(
    "assistant",
    "Membranes are replaced every 24 months. [manual.docx, Section 4]",
    answer_kind="verified",
    confidence="high",
    citations=[
        {"document_id": "d1", "file_name": "manual.docx", "locator": "Section 4", "quote": "24"}
    ],
    trace=[{"node": "is_use", "decision": "useful"}],
)


def test_turns_round_trip_in_order(store) -> None:
    conv = store.create_conversation("u1", "c1", "How often?")
    user = Turn("user", "How often?", standalone_question="How often are membranes replaced?")
    store.add_turn("u1", conv, user)
    store.add_turn("u1", conv, ASSISTANT)
    got = store.turns("u1", conv)
    assert [t.role for t in got] == ["user", "assistant"]
    assert got[0] == user
    # d1 is not in this database, so the default check reads it back as deleted (Task 1 rule)
    assert got[1].content == ASSISTANT.content and got[1].trace == ASSISTANT.trace
    assert (got[1].answer_kind, got[1].confidence) == ("verified", "high")


def test_add_turn_returns_the_next_seq(store) -> None:
    conv = store.create_conversation("u1", "c1", "t")
    assert store.add_turn("u1", conv, Turn("user", "q1")) == 1
    assert store.add_turn("u1", conv, Turn("assistant", "a1")) == 2


def test_list_conversations_is_per_owner_and_collection_newest_first(store, monkeypatch) -> None:
    ticks = iter(range(1, 100))
    monkeypatch.setattr("app.storage.chats.now", lambda: float(next(ticks)))  # no clock ties
    first = store.create_conversation("u1", "c1", "first")
    second = store.create_conversation("u1", "c1", "second")
    store.create_conversation("u1", "c2", "other collection")
    store.add_turn("u1", first, Turn("user", "q"))  # activity moves it to the top
    assert [c["id"] for c in store.list_conversations("u1", "c1")] == [first, second]
    assert store.list_conversations("u2", "c1") == []


def test_conversation_returns_its_record(store) -> None:
    conv = store.create_conversation("u1", "c1", "A title")
    rec = store.conversation("u1", conv)
    assert (rec["id"], rec["collection_id"], rec["title"]) == (conv, "c1", "A title")


def test_add_exchange_numbers_turns_1_to_4(store) -> None:
    conv = store.create_conversation("u1", "c1", "t")
    assert store.add_exchange("u1", conv, Turn("user", "q1"), Turn("assistant", "a1")) == (1, 2)
    assert store.add_exchange("u1", conv, Turn("user", "q2"), Turn("assistant", "a2")) == (3, 4)
    seqs = [r["seq"] for r in store.db.query("SELECT seq FROM messages ORDER BY seq")]
    assert seqs == [1, 2, 3, 4]
    assert [t.content for t in store.turns("u1", conv)] == ["q1", "a1", "q2", "a2"]


def test_add_exchange_stores_neither_turn_when_the_second_insert_fails(store) -> None:
    conv = store.create_conversation("u1", "c1", "t")
    bad = Turn("bogus", "a1")  # type: ignore[arg-type]  # the CHECK on role refuses it
    with pytest.raises(sqlite3.IntegrityError):
        store.add_exchange("u1", conv, Turn("user", "q1"), bad)
    assert store.turns("u1", conv) == []


def test_existing_database_gets_the_chat_tables_on_open(tmp_path) -> None:
    path = tmp_path / "old.sqlite"
    con = sqlite3.connect(path)  # a database from before Phase 5: no chat tables
    con.execute("CREATE TABLE collections (id TEXT PRIMARY KEY)")
    con.commit()
    con.close()
    db = Database(path)
    names = {r["name"] for r in db.query("SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert {"conversations", "messages"} <= names


def test_citation_of_a_present_document_is_kept_whole(tmp_path) -> None:
    db = Database(tmp_path / "app.sqlite")
    add_collection(db, "u1", "c1")
    store = ChatStore(db, document_exists=lambda owner, doc: doc == "d1")
    conv = store.create_conversation("u1", "c1", "t")
    store.add_turn("u1", conv, ASSISTANT)
    [turn] = store.turns("u1", conv)
    assert turn.citations == [{**ASSISTANT.citations[0], "deleted": False}]


# ------------------------------------------------------------ history window (Task 2)

from app.storage.chats import history_window  # noqa: E402


def exchange(n: int, kind: str | None = "verified") -> list[Turn]:
    return [Turn("user", f"q{n}"), Turn("assistant", f"a{n}", answer_kind=kind)]


def test_window_keeps_the_last_three_exchanges() -> None:
    turns = [t for n in range(1, 6) for t in exchange(n)]
    assert history_window(turns, max_exchanges=3, max_chars=1000) == [
        ("user", "q3"), ("assistant", "a3"), ("user", "q4"), ("assistant", "a4"),
        ("user", "q5"), ("assistant", "a5"),
    ]  # fmt: skip


def test_partial_answers_are_kept() -> None:
    assert history_window(exchange(1, "partial"), max_exchanges=3, max_chars=1000) == [
        ("user", "q1"),
        ("assistant", "a1"),
    ]


def test_not_found_and_chat_answers_are_left_out() -> None:
    turns = exchange(1, "not_found") + exchange(2, None) + exchange(3)
    assert history_window(turns, max_exchanges=3, max_chars=1000) == [
        ("user", "q1"), ("user", "q2"), ("user", "q3"), ("assistant", "a3"),
    ]  # fmt: skip


def test_long_turns_are_cut() -> None:
    text = " ".join(["word"] * 300)  # 1499 characters
    [(_, cut)] = history_window([Turn("user", text)], max_exchanges=3, max_chars=1000)
    assert len(cut) <= 1003 and cut.endswith("...") and text.startswith(cut[:-3])
    assert not cut[:-3].endswith(" ") and cut[:-3].split()[-1] == "word"  # at a word boundary


def test_one_long_word_is_hard_cut_not_emptied() -> None:
    word = "x" * 1500
    [(_, cut)] = history_window([Turn("user", word)], max_exchanges=3, max_chars=1000)
    assert cut == "x" * 1000 + "..."


def test_short_turns_are_not_changed() -> None:
    assert history_window([Turn("user", "short")], max_exchanges=3, max_chars=1000) == [
        ("user", "short")
    ]
