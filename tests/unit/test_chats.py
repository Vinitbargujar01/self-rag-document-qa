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


# ------------------------------------------- Phase 8 Task 2 (D-075): delete removes answers


def cite(doc: str, quote: str = "q") -> dict:
    return {"document_id": doc, "file_name": f"{doc}.txt", "locator": "p.1", "quote": quote}


def cited_exchange(store, conv, question: str, answer: str, docs: list[str], owner="u1") -> None:
    store.add_exchange(
        owner, conv, Turn("user", question),
        Turn("assistant", answer, answer_kind="verified", citations=[cite(d) for d in docs]),
    )  # fmt: skip


def test_remove_answers_citing_removes_the_answer_and_its_question(store) -> None:
    conv = store.create_conversation("u1", "c1", "t")
    cited_exchange(store, conv, "q about d1", "a1", ["d1"])
    cited_exchange(store, conv, "q about d2", "a2", ["d2"])
    cited_exchange(store, conv, "hello", "hi", [])
    assert store.remove_answers_citing("u1", "d1") == 1
    assert [t.content for t in store.turns("u1", conv)] == ["q about d2", "a2", "hello", "hi"]
    assert store.conversation("u1", conv)["removed_answers"] == 1


def test_an_answer_citing_deleted_and_kept_documents_is_removed(store) -> None:
    conv = store.create_conversation("u1", "c1", "t")
    cited_exchange(store, conv, "q both", "a both", ["d1", "d2"])
    cited_exchange(store, conv, "q only d2", "a d2", ["d2"])
    assert store.remove_answers_citing("u1", "d1") == 1
    assert [t.content for t in store.turns("u1", conv)] == ["q only d2", "a d2"]


def test_removal_is_scoped_to_the_owner(store) -> None:
    mine = store.create_conversation("u1", "c1", "t")
    other_db_owner = "u2"
    add_collection(store.db, other_db_owner, "cu2")
    theirs = store.create_conversation(other_db_owner, "cu2", "t")
    cited_exchange(store, mine, "q", "a", ["d1"])
    cited_exchange(store, theirs, "q", "a", ["d1"], owner=other_db_owner)
    assert store.remove_answers_citing("u1", "d1") == 1
    assert len(store.turns(other_db_owner, theirs)) == 2  # another owner's chat is untouched


def test_removed_count_adds_up_and_ignores_text_that_only_mentions_the_id(store) -> None:
    conv = store.create_conversation("u1", "c1", "t")
    mention = Turn("assistant", "d1 is not cited here", answer_kind="verified")
    store.add_exchange("u1", conv, Turn("user", "about d1 please"), mention)
    cited_exchange(store, conv, "q1", "a1", ["d1"])
    cited_exchange(store, conv, "q2", "a2", ["d1"])
    assert store.remove_answers_citing("u1", "d1") == 2
    assert store.remove_answers_citing("u1", "d1") == 0
    assert store.conversation("u1", conv)["removed_answers"] == 2
    assert len(store.turns("u1", conv)) == 2  # the text-only mention stays


def test_history_and_listing_work_with_gaps_in_seq(store) -> None:
    conv = store.create_conversation("u1", "c1", "t")
    cited_exchange(store, conv, "q1", "a1", ["d1"])
    cited_exchange(store, conv, "q2", "a2", ["d2"])
    store.remove_answers_citing("u1", "d1")  # seq 1 and 2 are gone
    cited_exchange(store, conv, "q3", "a3", ["d2"])  # the next seq is max + 1
    turns = store.turns("u1", conv)
    assert [t.content for t in turns] == ["q2", "a2", "q3", "a3"]
    window = history_window(turns, max_exchanges=5, max_chars=100)
    assert [c for _, c in window] == ["q2", "a2", "q3", "a3"]
    assert [c["id"] for c in store.list_conversations("u1", "c1")] == [conv]


def test_an_answer_finished_after_the_delete_shows_the_citation_as_deleted(tmp_path) -> None:
    """Review Focus 1: a question that was already running when its document was deleted
    stores an answer that cites the gone document; it is shown with the quote left out."""
    db = Database(tmp_path / "app.sqlite")
    add_collection(db, "u1", "c1")
    gone = ChatStore(db, document_exists=lambda owner, doc: False)
    conv = gone.create_conversation("u1", "c1", "t")
    cited_exchange(gone, conv, "q", "a", ["d1"])
    [_, answer] = gone.turns("u1", conv)
    assert answer.citations[0]["deleted"] is True and answer.citations[0]["quote"] == ""


def test_the_migration_adds_removed_answers_to_an_old_database(tmp_path) -> None:
    path = tmp_path / "old.sqlite"
    con = sqlite3.connect(path)
    con.execute(
        "CREATE TABLE conversations (id TEXT PRIMARY KEY, owner_id TEXT NOT NULL,"
        " collection_id TEXT NOT NULL, title TEXT NOT NULL, created_at REAL NOT NULL,"
        " updated_at REAL NOT NULL)"
    )
    con.execute("INSERT INTO conversations VALUES ('c', 'u1', 'x', 't', 1, 1)")
    con.commit()
    con.close()
    db = Database(path)
    assert db.one("SELECT removed_answers FROM conversations WHERE id = 'c'")[0] == 0


def test_a_quote_that_mentions_the_id_is_not_a_citation_of_it(store) -> None:
    conv = store.create_conversation("u1", "c1", "t")
    store.add_exchange("u1", conv, Turn("user", "q"),
                       Turn("assistant", "a", answer_kind="verified",
                            citations=[cite("d2", quote="see d1 for details")]))  # fmt: skip
    assert store.remove_answers_citing("u1", "d1") == 0
    assert len(store.turns("u1", conv)) == 2
