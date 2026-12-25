"""Phase 6 Task 12 (D-066): the Streamlit app, run with AppTest against a fake API client.
No server, no browser, no network."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from app.ui.client import ApiError

SCRIPT = str(Path(__file__).resolve().parents[2] / "app" / "ui" / "streamlit_app.py")
KEY = "AIzaFAKE-ui-key-000000000000000000000"

TRACE = [
    {"node": "analyze_query", "decision": "lookup", "reason": "r", "duration_ms": 900.0,
     "tokens": 250, "cost": 0.0, "cached": False, "waited_s": 0.0},
    {"node": "retrieve", "decision": "5 chunks", "reason": "hybrid", "duration_ms": 40.0,
     "tokens": 0, "cost": 0.0, "cached": False, "waited_s": 0.0},
    {"node": "is_sup", "decision": "fully_supported", "reason": "r", "duration_ms": 700.0,
     "tokens": 500, "cost": 0.0, "cached": False, "waited_s": 4.5},
]  # fmt: skip
VERIFIED = {
    "conversation_id": "conv1", "answer": "E-47 means the inlet pressure is too low.",
    "answer_kind": "verified", "confidence": "medium", "standalone_question": "q",
    "trace": TRACE, "llm_calls": 5,
    "citations": [{"document_id": "d1", "file_name": "manual.docx",
                   "locator": "[manual.docx, § Troubleshooting]",
                   "quote": "Error E-47 means the inlet pressure is too low."}],
}  # fmt: skip


class FakeClient:
    def __init__(self, key_source="none", collections=None, events=None, set_key_error=None):
        self.key = {"source": key_source, "key_id": None if key_source == "none" else "0c42e90a"}
        self._collections = (
            collections
            if collections is not None
            else [{"id": "c1", "name": "benchmark", "created_at": 1.0, "needs_reindex": 0}]
        )
        self.events = (
            events if events is not None else [("trace", e) for e in TRACE] + [("answer", VERIFIED)]
        )
        self.set_key_error = set_key_error
        self.calls: list[tuple] = []
        self._messages: list[dict] = []

    def health(self):
        return {"ok": True, "key": self.key}

    def key_status(self):
        return self.key

    def set_key(self, key):
        self.calls.append(("set_key", key))
        if self.set_key_error:
            raise self.set_key_error
        self.key = {"source": "ui", "key_id": "1234abcd"}
        return self.key

    def remove_key(self):
        self.calls.append(("remove_key",))
        self.key = {"source": "none", "key_id": None}
        return self.key

    def usage(self):
        return {"key": self.key, "models": [{"model": "m", "requests_today": 7, "budget": 450}]}

    def collections(self):
        return self._collections

    def create_collection(self, name):
        self.calls.append(("create_collection", name))
        self._collections.append({"id": "c2", "name": name, "created_at": 2.0, "needs_reindex": 0})
        return {"id": "c2", "name": name}

    def documents(self, cid):
        return [{"id": "d1", "file_name": "manual.docx", "kind": "docx", "status": "ready",
                 "error": None, "size_bytes": 10, "title": "m", "summary_status": "skipped",
                 "chunks": 5}]  # fmt: skip

    def report(self, doc_id):
        return {"file_name": "manual.docx", "status": "ready", "summary_status": "skipped",
                "summary_error": "not requested", "pages": None, "chunks": 5}  # fmt: skip

    def summary_estimate(self, doc_id):
        return {"estimate": 2, "max_requests": 8}

    def summarize(self, doc_id):
        self.calls.append(("summarize", doc_id))
        return {"summary_status": "done"}

    def delete_document(self, doc_id):
        self.calls.append(("delete", doc_id))
        return {"deleted": doc_id}

    def upload(self, cid, filename, data):
        self.calls.append(("upload", cid, filename, len(data)))
        return {"document_id": "d9", "status": "queued", "kind": "txt", "notes": []}

    def conversations(self, cid):
        return [{"id": "conv1", "title": "earlier question", "collection_id": cid}]

    def start_conversation(self, cid, first_question):
        self.calls.append(("start", cid, first_question))
        return {"id": "conv1"}

    def messages(self, conv_id):
        return self._messages

    def ask(self, conv_id, question, doc_ids=None):
        self.calls.append(("ask", conv_id, question, doc_ids))
        for kind, payload in self.events:
            if kind == "raise":
                raise payload
            yield kind, payload


def run(client: FakeClient, view: str | None = None) -> AppTest:
    at = AppTest.from_file(SCRIPT, default_timeout=30)
    at.session_state["client"] = client
    if view:
        at.session_state["view"] = view
    return at.run()


def run_docs(client: FakeClient) -> AppTest:
    return run(client, "Documents")


def texts(at: AppTest) -> str:
    parts = [e.value for e in at.markdown] + [e.value for e in at.caption]
    for group in (at.error, at.warning, at.info, at.success):
        parts += [str(e.value) for e in group]
    parts += [e.value for e in at.sidebar.markdown] + [e.label for e in at.expander]
    return "\n".join(str(p) for p in parts)


# ------------------------------------------------------------------ start and key panel


def test_the_app_renders_and_asks_for_a_key_first() -> None:
    at = run(FakeClient())
    assert not at.exception
    # Clean Pro: the badge says it; the sentence is a quiet caption, not a yellow box
    assert any("No API key" in c.value for c in at.sidebar.caption)
    assert not at.sidebar.warning


def test_the_first_run_shows_the_four_steps_when_there_is_no_collection() -> None:
    at = run(FakeClient(collections=[]))
    assert not at.exception
    body = texts(at)
    for step in ("Add your API key", "Choose or create a collection", "Upload", "Ask"):
        assert step in body


def test_the_key_form_sends_the_key_and_clears_the_field() -> None:
    client = FakeClient()
    at = run(client)
    at.sidebar.text_input(key="api_key_input").input(KEY)
    at.sidebar.button(key="FormSubmitter:key_form-Check and use").click().run()
    assert ("set_key", KEY) in client.calls
    assert at.sidebar.text_input(key="api_key_input").value == ""
    assert at.session_state["api_key_input"] == ""  # the key is not kept in the UI process
    assert any("Using your key" in m.value for m in at.sidebar.markdown)


def test_a_refused_key_shows_googles_message_and_stays_visible() -> None:
    error = ApiError(422, "KeyCheckFailed", "HTTP 400 INVALID_ARGUMENT: API key not valid")
    client = FakeClient(set_key_error=error)
    at = run(client)
    at.sidebar.text_input(key="api_key_input").input("AIza-wrong")
    at.sidebar.button(key="FormSubmitter:key_form-Check and use").click().run()
    assert any("API key not valid" in str(e.value) for e in at.sidebar.error)
    at.run()  # another rerun: the error is still shown until the key is fixed
    assert any("API key not valid" in str(e.value) for e in at.sidebar.error)


def test_the_environment_key_is_named_and_usage_is_shown() -> None:
    at = run(FakeClient(key_source="env"))
    body = "\n".join(m.value for m in at.sidebar.markdown) + "\n".join(
        c.value for c in at.sidebar.caption
    )
    assert "key from .env" in body and "7 of 450" in body


# ------------------------------------------------------------------ chat


def test_a_question_streams_its_steps_then_shows_the_verified_answer() -> None:
    client = FakeClient(key_source="ui")
    at = run(client)
    at.chat_input[0].set_value("What does E-47 mean?").run()
    assert not at.exception
    assert ("ask", "conv1", "What does E-47 mean?", None) in client.calls
    body = texts(at)
    assert "inlet pressure is too low" in body
    assert "medium" in body.lower() and "manual.docx, § Troubleshooting" in body
    assert "rate limit" in body.lower()  # is_sup waited 4.5 s (SPEC.md:138)
    assert at.status and at.status[0].state == "complete"


def test_no_answer_is_shown_when_the_stream_ends_in_an_error() -> None:
    events = [("trace", TRACE[0]), ("error", {"status": 503, "error": "RateLimitedError",
              "message": "HTTP 503 UNAVAILABLE: high demand"})]  # fmt: skip
    at = run(FakeClient(key_source="ui", events=events))
    at.chat_input[0].set_value("q").run()
    body = texts(at)
    assert "inlet pressure" not in body
    assert any("busy" in str(e.value).lower() for e in at.error)
    assert at.status[0].state == "error"


def test_a_refused_request_explains_what_to_do() -> None:
    events = [("raise", ApiError(502, "ProviderRequestError", "HTTP 403 PERMISSION_DENIED",
                                 provider_status=403))]  # fmt: skip
    at = run(FakeClient(key_source="ui", events=events))
    at.chat_input[0].set_value("q").run()
    assert any("Change the key" in str(e.value) for e in at.error)


def test_a_not_found_answer_is_shown_as_not_found() -> None:
    reply = {**VERIFIED, "answer": "The documents do not answer this question.",
             "answer_kind": "not_found", "confidence": "low", "citations": []}  # fmt: skip
    at = run(FakeClient(key_source="ui", events=[("answer", reply)]))
    at.chat_input[0].set_value("q").run()
    body = texts(at)
    assert "do not answer" in body and "not found" in body.lower()


def test_document_and_model_text_is_shown_as_plain_text() -> None:
    reply = {**VERIFIED, "answer": "See ![x](http://evil.example/p.png) **now**",
             "citations": [{"document_id": "d1", "file_name": "m.md", "locator": "[m.md]",
                            "quote": "![y](http://evil.example/q.png)"}]}  # fmt: skip
    at = run(FakeClient(key_source="ui", events=[("answer", reply)]))
    at.chat_input[0].set_value("q").run()
    rendered = [e.value for e in at.markdown]
    assert not any("![x](" in v or "![y](" in v or "**now**" in v for v in rendered)
    assert any("evil.example/p.png" in v for v in rendered)  # still shown, as text


def test_a_deleted_document_citation_is_marked() -> None:
    client = FakeClient(key_source="ui")
    client._messages = [
        {"role": "user", "content": "q", "answer_kind": None, "confidence": None,
         "citations": [], "trace": [], "standalone_question": "q"},
        {"role": "assistant", "content": "old answer", "answer_kind": "verified",
         "confidence": "high", "citations": [{"document_id": "dx", "file_name": "gone.pdf",
         "locator": "[gone.pdf, p.2]", "quote": "", "deleted": True}], "trace": [],
         "standalone_question": None},
    ]  # fmt: skip
    at = run(client)
    assert "document deleted" in texts(at)


# ------------------------------------------------------------------ documents


def test_summarize_shows_its_maximum_and_is_off_without_a_key() -> None:
    at = run_docs(FakeClient(key_source="none"))
    button = at.button(key="summarize_d1")
    assert "at most 8 requests" in button.label and button.disabled


def test_summarize_calls_the_api_with_a_key() -> None:
    client = FakeClient(key_source="ui")
    at = run_docs(client)
    at.button(key="summarize_d1").click().run()
    assert ("summarize", "d1") in client.calls


def test_delete_needs_a_confirmation() -> None:
    client = FakeClient(key_source="ui")
    at = run_docs(client)
    at.button(key="delete_d1").click().run()
    assert ("delete", "d1") not in client.calls
    at.checkbox(key="confirm_d1").check().run()
    at.button(key="delete_d1").click().run()
    assert ("delete", "d1") in client.calls


def test_a_server_that_is_down_is_explained() -> None:
    class Down(FakeClient):
        def health(self):
            raise ApiError(0, "Unreachable", "the app server is not running (refused)")

    at = run(Down())
    assert any("not running" in str(e.value) for e in at.error)
    assert "run_app.sh" in texts(at)


@pytest.mark.parametrize("status", ["skipped"])
def test_a_summary_not_requested_is_called_not_made_yet(status) -> None:
    at = run_docs(FakeClient(key_source="ui"))
    assert "not made yet" in texts(at).lower()


def test_a_one_part_document_says_part() -> None:
    class One(FakeClient):
        def documents(self, cid):
            return [{**super().documents(cid)[0], "chunks": 1}]

    at = run_docs(One(key_source="ui"))
    assert any("1 part," in e.label for e in at.expander)


# ------------------------------------------------------------------ group 6.2 review fixes


class Recording(FakeClient):
    """Conversations are created for real: start returns conv1, conv2, ..."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self._convs: list[dict] = []

    def conversations(self, cid):
        return list(reversed(self._convs))

    def start_conversation(self, cid, first_question):
        new = f"conv{len(self._convs) + 1}"
        self._convs.append({"id": new, "title": first_question, "collection_id": cid})
        self.calls.append(("start", cid, first_question))
        return {"id": new}


def test_a_follow_up_stays_in_the_conversation_the_first_question_started() -> None:
    client = Recording(key_source="ui")
    at = run(client)
    at.chat_input[0].set_value("first").run()
    at.chat_input[0].set_value("follow up").run()
    asks = [c for c in client.calls if c[0] == "ask"]
    assert [a[1] for a in asks] == ["conv1", "conv1"]
    assert [c for c in client.calls if c[0] == "start"] == [("start", "c1", "first")]


def test_an_api_error_during_the_page_is_a_message_not_a_traceback() -> None:
    class Gone(FakeClient):
        def report(self, doc_id):
            raise ApiError(404, "NotFoundError", "document not found")

    at = run_docs(Gone(key_source="ui"))
    assert not at.exception
    assert any("no longer exists" in str(e.value) for e in at.error)


def test_dollar_amounts_are_shown_as_text_not_math() -> None:
    reply = {**VERIFIED, "answer": "The fee is $5 and the late fee is $10."}
    at = run(FakeClient(key_source="ui", events=[("answer", reply)]))
    at.chat_input[0].set_value("q").run()
    assert any(r"\$5" in m.value and r"\$10" in m.value for m in at.markdown)


def test_file_names_and_error_text_are_escaped() -> None:
    class Odd(FakeClient):
        def upload(self, cid, filename, data):
            raise ApiError(422, "UploadRejectedError", "PDF could not be opened: ![p](http:h)")

    from app.ui.streamlit_app import hint, plain

    run(Odd(key_source="ui"))
    assert "![p](" not in hint(ApiError(422, "UploadRejectedError", "x ![p](http:h)"))
    assert plain("![x](http:host).pdf").startswith("\\!\\[x\\]")


def test_the_key_form_triggers_one_more_run() -> None:
    """The callback blanks the field and asks for one more run, so Streamlit's copy of the
    submitted value is replaced. (AppTest's simulated browser re-sends what the test typed on
    every run, so the browser-side copy itself cannot be checked here.)"""
    client = FakeClient()
    at = run(client)
    at.sidebar.text_input(key="api_key_input").input(KEY)
    at.sidebar.button(key="FormSubmitter:key_form-Check and use").click().run()
    assert "rerun_after_key" not in at.session_state  # the extra run happened
    assert at.session_state["api_key_input"] == ""


def test_a_stream_without_an_answer_or_error_stops_the_spinner() -> None:
    at = run(FakeClient(key_source="ui", events=[("trace", TRACE[0])]))
    at.chat_input[0].set_value("q").run()
    assert at.status[0].state == "error"
    assert any("did not arrive" in str(e.value) for e in at.error)


def test_a_timeout_is_not_called_a_stopped_server() -> None:
    from app.ui.streamlit_app import hint

    message = hint(ApiError(0, "Timeout", "the server took too long"))
    assert "not running" not in message and "still working" in message


def test_a_deleted_document_disappears_at_once() -> None:
    class Deleting(FakeClient):
        def __init__(self, **kw):
            super().__init__(**kw)
            self.gone = False

        def documents(self, cid):
            return [] if self.gone else super().documents(cid)

        def delete_document(self, doc_id):
            self.gone = True
            return super().delete_document(doc_id)

    client = Deleting(key_source="ui")
    at = run_docs(client)
    at.checkbox(key="confirm_d1").check().run()
    at.button(key="delete_d1").click().run()
    assert not any(b.key == "delete_d1" for b in at.button)
    assert any("Deleted manual.docx" in str(s.value) for s in at.success)


def test_a_new_collection_is_selected_after_create() -> None:
    client = FakeClient(key_source="ui")
    at = run(client)
    at.sidebar.text_input(key="new_collection_name").input("Reports")
    at.sidebar.button(key="FormSubmitter:new_collection-Create").click().run()
    assert ("create_collection", "Reports") in client.calls
    assert at.sidebar.selectbox(key="collection_idx").value == 1  # the new one


def test_an_empty_collection_name_is_explained() -> None:
    at = run(FakeClient(key_source="ui"))
    at.sidebar.button(key="FormSubmitter:new_collection-Create").click().run()
    assert any("name" in str(w.value).lower() for w in at.sidebar.warning)


# ------------------------------------------------------- pre-Phase-7 review: small items


def test_a_report_is_shown_as_plain_lines() -> None:  # C1
    at = run_docs(FakeClient())
    shown = texts(at)
    assert "Status: ready" in shown and "Parts: 5" in shown
    assert "Summary: not made yet" in shown
    assert len(at.json) == 0


def test_upload_files_reports_each_file_and_counts_successes() -> None:  # C2
    from app.ui.streamlit_app import upload_files

    class Mixed(FakeClient):
        def upload(self, cid, filename, data):
            if filename == "bad.pdf":
                raise ApiError(422, "UploadRejectedError", "PDF could not be opened")
            return super().upload(cid, filename, data)

    class File:
        def __init__(self, name):
            self.name = name

        def getvalue(self):
            return b"x"

    notes, ok = upload_files(Mixed(), "c1", [File("a.txt"), File("bad.pdf")])
    assert ok == 1
    assert notes[0] == ("success", "a.txt: processing")
    assert notes[1][0] == "error" and "bad.pdf" in notes[1][1]


def test_the_upload_box_is_new_after_each_upload_round() -> None:  # C2
    at = run_docs(FakeClient())
    assert at.session_state["upload_round"] == 0
    at.session_state["upload_round"] = 1
    at.run()
    assert "uploads_1" in at.session_state and "uploads_0" not in at.session_state


def test_the_request_count_is_read_after_the_question() -> None:  # C4
    class Counting(FakeClient):
        def usage(self):
            asked = sum(1 for c in self.calls if c[0] == "ask")
            return {"key": self.key, "models": [{"model": "m", "requests_today": 5 * asked,
                                                 "budget": 450}]}  # fmt: skip

    at = run(Counting(key_source="ui"))
    at.chat_input[0].set_value("q").run()
    captions = [c.value for c in at.sidebar.caption]
    assert "Requests today on this key: 5 of 450" in captions


# ------------------------------------------------------ D-070: Clean Pro badges and layout

MALICIOUS = ["<img src=x onerror=alert(1)>", "![p](http://h)", "x] :red-badge[fake", "$5",
             "1. item"]  # fmt: skip


def test_badges_escape_document_text() -> None:
    from app.ui.streamlit_app import badge, plain

    for text in MALICIOUS:
        out = badge(text, "gray")
        assert out == f":gray-badge[{plain(text)}]"
        assert out.count("-badge[") == 1  # a label can't open a second badge
        assert "![p](" not in out and "<img" not in out.replace("\\<img", "")


def test_long_labels_are_cut_with_an_ellipsis() -> None:
    from app.ui.streamlit_app import badge

    out = badge("a" * 60, "gray")
    assert out == ":gray-badge[" + "a" * 48 + "…]"
    assert badge("Ready", "green", ":material/check:") == ":green-badge[:material/check: Ready]"


def test_badge_rejects_unknown_colors() -> None:
    from app.ui.streamlit_app import badge

    with pytest.raises(ValueError):
        badge("x", "pink")


def test_stats_row_counts_documents_parts_and_ready() -> None:
    at = run_docs(FakeClient())
    metrics = {m.label: m.value for m in at.metric}
    assert metrics == {"Documents": "1", "Searchable parts": "5", "Ready": "1"}


def test_the_key_status_is_a_badge() -> None:
    with_key = "\n".join(m.value for m in run(FakeClient(key_source="ui")).sidebar.markdown)
    without = "\n".join(m.value for m in run(FakeClient()).sidebar.markdown)
    assert ":green-badge[" in with_key and "Key active" in with_key
    assert ":orange-badge[" in without and "No key yet" in without


def test_the_header_has_the_tagline() -> None:
    assert "checked against your files" in texts(run(FakeClient()))


def test_documents_show_status_badges() -> None:
    body = texts(run_docs(FakeClient()))
    assert ":green-badge[:material/check_circle: Ready]" in body
    assert ":orange-badge[Summary not made yet]" in body


def test_file_icons_by_type() -> None:
    from app.ui.streamlit_app import file_icon

    assert file_icon("a.PDF") == ":material/picture_as_pdf:"
    assert file_icon("b.docx") == ":material/description:"
    assert file_icon("c.txt") == file_icon("d.md") == ":material/article:"
    assert file_icon("noext") == ":material/draft:"


def test_answer_card_has_kind_confidence_and_source_chips() -> None:
    at = run(FakeClient(key_source="ui"))
    at.chat_input[0].set_value("What does E-47 mean?").run()
    body = texts(at)
    assert ":green-badge[:material/verified: Verified answer]" in body
    assert ":violet-badge[Confidence: medium]" in body
    assert ":gray-badge[:material/description: manual.docx, § Troubleshooting]" in body


def test_a_deleted_source_chip_says_document_deleted() -> None:
    from app.ui.streamlit_app import source_chips

    chips = source_chips([{"file_name": "gone.pdf", "locator": "[gone.pdf, p.2]", "quote": "",
                           "deleted": True}])  # fmt: skip
    assert chips == [":red-badge[:material/link_off: gone.pdf, p.2 · document deleted]"]


def test_injected_text_in_a_source_is_escaped() -> None:
    reply = {**VERIFIED, "citations": [{"document_id": "d1", "file_name": "m.md",
             "locator": "[x] :red-badge[fake]", "quote": "q"}]}  # fmt: skip
    at = run(FakeClient(key_source="ui", events=[("answer", reply)]))
    at.chat_input[0].set_value("q").run()
    body = texts(at)
    assert ":red-badge[fake" not in body and "red\\-badge\\[fake" in body  # plain() escapes


# ------------------------------------------- Phase 8 Task 2 (D-075): removed answers note


class RemovedClient(FakeClient):
    def __init__(self, removed):
        super().__init__(key_source="env")
        self.removed = removed

    def conversations(self, cid):
        row = {"id": "conv1", "title": "earlier question", "collection_id": cid}
        if self.removed is not None:
            row["removed_answers"] = self.removed
        return [row]


def chat_tab_text(client) -> str:
    return texts(run(client))


@pytest.mark.parametrize(
    ("removed", "expected"),
    [(2, "2 answers removed: their source was deleted."),
     (1, "1 answer removed: their source was deleted.")],
)  # fmt: skip
def test_conversation_shows_how_many_answers_were_removed(removed, expected) -> None:
    assert expected in chat_tab_text(RemovedClient(removed))


@pytest.mark.parametrize("removed", [0, None])
def test_conversation_shows_no_note_when_nothing_was_removed(removed) -> None:
    assert "removed: their source was deleted" not in chat_tab_text(RemovedClient(removed))


# ------------------------------------------- Phase 8 Task 6 (D-075): the question's time limit


def test_ui_waits_longer_than_the_slowest_gap_between_two_events() -> None:
    """The question streams one event per step, so the UI's wait is a read timeout between two
    events, not a total. With the call policy (D-076) a step stops starting retries once the
    question's time is up, so the slowest step runs at most to the limit plus one attempt that was
    already in flight plus a rate-limit wait that was already under way."""
    from app.config import Settings
    from app.ui.client import QUESTION_TIMEOUT

    s = Settings.model_construct()  # the field defaults, never an exported SELFRAG_* value
    rate_wait = 60.0  # the limiter holds a call back for at most one minute window
    slowest_gap = s.question_time_limit_seconds + s.llm_timeout_seconds + rate_wait
    assert slowest_gap <= QUESTION_TIMEOUT


def test_quick_check_timeout_covers_writing_plus_bounded_questions() -> None:
    """One request that returns when everything is done: the writing call (no retries: one
    attempt and a rate wait) plus each question at its limit plus the same one-attempt overrun."""
    from app.config import Settings
    from app.ui.client import QUICK_CHECK_TIMEOUT

    s = Settings.model_construct()  # the field defaults, never an exported SELFRAG_* value
    rate_wait = 60.0
    writing = s.llm_timeout_seconds + rate_wait
    per_question = s.question_time_limit_seconds + s.llm_timeout_seconds + rate_wait
    assert writing + s.quick_check_questions * per_question <= QUICK_CHECK_TIMEOUT


def test_a_timed_out_answer_is_labelled_took_too_long_not_not_found() -> None:
    reply = {**VERIFIED, "answer": "This question took longer than the time limit (180 s).",
             "answer_kind": "timeout", "confidence": "low", "citations": []}  # fmt: skip
    at = run(FakeClient(key_source="ui", events=[("answer", reply)]))
    at.chat_input[0].set_value("q").run()
    body = texts(at).lower()
    assert "took too long" in body and "not found in the documents" not in body


# ------------------------------------------- Phase 8 Task 9 (D-075): feedback on answers


class FeedbackClient(FakeClient):
    def __init__(self, stored=None):
        super().__init__(key_source="env")
        self.stored = stored
        self._messages = [
            {"role": "user", "content": "q", "id": "m1", "feedback": None},
            {**VERIFIED, "role": "assistant", "content": VERIFIED["answer"], "id": "m2",
             "feedback": stored},
        ]  # fmt: skip

    def set_feedback(self, message_id, value):
        self.calls.append(("set_feedback", message_id, value))
        return {"id": message_id, "feedback": value}


@pytest.mark.parametrize(("stored", "expected"), [("up", 1), ("down", 0), (None, None)])
def test_answer_shows_feedback_control_with_stored_value(stored, expected) -> None:
    at = run(FeedbackClient(stored))
    controls = at.feedback
    assert len(controls) == 1  # one per assistant answer, none under the user's question
    assert controls[0].value == expected


def test_clicking_thumbs_saves_the_feedback_for_that_answer() -> None:
    client = FeedbackClient(None)
    at = run(client)
    at.feedback[0].set_value(1).run()  # thumbs up
    assert ("set_feedback", "m2", "up") in client.calls
    at.feedback[0].set_value(0).run()  # changed to thumbs down
    assert ("set_feedback", "m2", "down") in client.calls


# ------------------------------------------- Phase 8 Task 11 (D-075): the quick check button

ROWS = [
    {"question": "How often is the seal replaced?", "outcome": "answered",
     "answer": "Every year.", "citations": []},
    {"question": "Who wrote it?", "outcome": "not found", "answer": "Not found.", "citations": []},
]  # fmt: skip


class QuickCheckClient(FakeClient):
    def __init__(self, summary_status="done", key_source="env"):
        super().__init__(key_source=key_source)
        self.summary_status = summary_status

    def documents(self, cid):
        return [{"id": "d1", "file_name": "manual.docx", "status": "ready", "chunks": 5,
                 "summary_status": self.summary_status, "error": None, "kind": "docx",
                 "created_at": 1.0}]  # fmt: skip

    def report(self, doc_id):
        return {"file_name": "manual.docx", "pages": 3}

    def summary_estimate(self, doc_id):
        return {"estimate": 1, "max_requests": 1}

    def quick_check_estimate(self, doc_id):
        self.calls.append(("quick_check_estimate", doc_id))
        return {"questions": 3, "max_requests": 61, "typical_requests": 16, "summary_ready": True}

    def quick_check(self, doc_id):
        self.calls.append(("quick_check", doc_id))
        return {"rows": ROWS}


def quick_button(at):
    return [b for b in at.button if b.key == "quickcheck_d1"]


def test_quick_check_button_shows_estimate_before_running() -> None:
    client = QuickCheckClient()
    at = run_docs(client)
    [button] = quick_button(at)
    assert "at most 61 requests" in button.label and "about 16" in button.label
    assert not [c for c in client.calls if c[0] == "quick_check"]  # nothing ran yet
    button.click().run()
    assert ("quick_check", "d1") in client.calls
    body = texts(at)
    assert "How often is the seal replaced?" in body and "Every year." in body
    assert "answered" in body and "not found" in body


def test_quick_check_is_disabled_without_a_key() -> None:
    at = run_docs(QuickCheckClient(key_source="none"))
    [button] = quick_button(at)
    assert button.disabled


def test_quick_check_asks_for_the_summary_first() -> None:
    client = QuickCheckClient(summary_status="skipped")
    at = run_docs(client)
    assert not quick_button(at)
    assert "Make the summary first" in texts(at)
    assert not [c for c in client.calls if c[0].startswith("quick_check")]  # not even the estimate


def test_a_failed_quick_check_shows_the_plain_message() -> None:
    class Failing(QuickCheckClient):
        def quick_check(self, doc_id):
            raise ApiError(503, "ProviderUnavailableError", "high demand", None)

    at = run_docs(Failing())
    quick_button(at)[0].click().run()
    assert "Google is busy right now" in texts(at)


# ------------------------------------------- Phase 8 follow-up Task 6 (D-076): UI details


def test_a_failed_feedback_save_puts_the_control_back() -> None:
    class Failing(FeedbackClient):
        def set_feedback(self, message_id, value):
            raise ApiError(503, "ProviderUnavailableError", "down", None)

    at = run(Failing("up"))
    assert at.feedback[0].value == 1
    at.feedback[0].set_value(0).run()  # the save fails
    assert at.feedback[0].value == 1  # back to what is stored, not a thumb that was never saved
    assert "Could not save your feedback" in " ".join(t.value for t in at.toast)


def test_a_quick_check_with_no_rows_says_so() -> None:
    class Empty(QuickCheckClient):
        def quick_check(self, doc_id):
            return {"rows": []}

    at = run_docs(Empty())
    quick_button(at)[0].click().run()
    assert "No test questions could be written" in texts(at)


def test_an_error_row_shows_its_hint_first() -> None:
    class Errored(QuickCheckClient):
        def quick_check(self, doc_id):
            return {"rows": [{"question": "Q?", "outcome": "error",
                              "answer": "RateLimitedError: 503 UNAVAILABLE",
                              "hint": "Google is busy right now. Try again in a few minutes.",
                              "citations": []}]}  # fmt: skip

    at = run_docs(Errored())
    quick_button(at)[0].click().run()
    assert "Google is busy right now" in texts(at)


def test_a_running_quick_check_conflict_is_shown_as_is() -> None:
    """The server's 409 text is already a whole sentence; it is not the "question" conflict."""
    from app.ui.streamlit_app import hint

    err = ApiError(409, "Conflict", "A quick check of this document is already running.", None)
    assert hint(err) == "A quick check of this document is already running. Wait for it to finish."


def test_the_question_and_quick_check_conflicts_are_shown_once() -> None:
    from app.ui.streamlit_app import hint

    for text in ("A question is running. Wait for it to finish, then run the quick check.",
                 "A quick check is running. Wait for it to finish, then ask again."):  # fmt: skip
        assert hint(ApiError(409, "Conflict", text, None)) == text


def test_the_key_panel_says_each_key_has_its_own_budget_only_per_project() -> None:
    """Pre-Phase-9 review (D-079): requests are counted per key (D-066); two keys of one Google
    project share Google's real limit, so the panel says so."""
    at = run(FakeClient())
    assert any("different Google project" in c.value for c in at.sidebar.caption)


def test_the_new_409s_get_their_own_advice() -> None:
    """Review of the D-079 fixes: not 'wait for the running question'."""
    from app.ui.streamlit_app import hint

    dup = hint(ApiError(409, "DuplicateCollectionError", "a collection named 'M' already exists"))
    assert "another name" in dup and "running question" not in dup
    busy = hint(ApiError(409, "DocumentNotReadyError", "document is not indexed yet"))
    assert "ready" in busy and "running question" not in busy


def test_a_too_short_key_is_not_blamed_on_google() -> None:
    """Manual check of D-079: the key was never sent to Google, so the panel must not say so."""
    error = ApiError(422, "KeyTooShort", "this is too short to be an API key")
    at = run(FakeClient(set_key_error=error))
    at.sidebar.text_input(key="api_key_input").input("abc")
    at.sidebar.button(key="FormSubmitter:key_form-Check and use").click().run()
    shown = [str(e.value) for e in at.sidebar.error]
    assert "this is too short to be an API key" in shown[0] and "Google" not in shown[0]


# ------------------------------------------- D-081: chat-first layout


def shown_view(at: AppTest) -> str:
    return "Documents" if at.metric else "Chat"


def test_the_app_opens_on_chat_when_a_document_is_ready_else_on_documents() -> None:
    class NoDocs(FakeClient):
        def documents(self, cid):
            return []

    assert shown_view(run(FakeClient())) == "Chat"
    assert shown_view(run(NoDocs())) == "Documents"


def test_a_new_collection_opens_on_documents() -> None:
    class PerCollection(FakeClient):
        def documents(self, cid):
            return super().documents(cid) if cid == "c1" else []

    at = run(PerCollection())
    assert shown_view(at) == "Chat"
    at.sidebar.text_input(key="new_collection_name").input("Reports")
    at.sidebar.button(key="FormSubmitter:new_collection-Create").click().run()
    assert shown_view(at) == "Documents"


def test_the_question_box_is_pinned_to_the_page_bottom_and_only_in_chat() -> None:
    """Streamlit pins st.chat_input only when no container (a tab, a column) holds it."""
    at = run(FakeClient(key_source="ui"))
    assert not at.tabs
    assert any(c is at.chat_input[0] for block in at._tree.children.values()
               for c in block.children.values())  # a direct child of the page  # fmt: skip
    assert not run_docs(FakeClient(key_source="ui")).chat_input


def test_the_chosen_conversation_and_filter_survive_a_visit_to_documents() -> None:
    client = FakeClient(key_source="ui")
    at = run(client)
    at.multiselect(key="doc_filter").select("d1").run()
    at.selectbox(key="conversation").select_index(0).run()  # New conversation
    at.session_state["view"] = "Documents"
    at.run()
    at.session_state["view"] = "Chat"
    at.run()
    assert at.multiselect(key="doc_filter").value == ["d1"]
    # "" and not None: Streamlit shows None as "Choose an option", not "New conversation"
    assert at.selectbox(key="conversation").value == ""


def test_a_filter_from_another_collection_is_dropped() -> None:
    at = run(FakeClient(key_source="ui"))
    at.session_state["doc_filter"] = ["gone"]
    at.run()
    assert not at.exception and at.multiselect(key="doc_filter").value == []


def test_the_switch_is_hidden_while_a_question_runs() -> None:
    """Using it would stop the stream: the answer lost, its requests already spent."""
    import streamlit as st

    class MidQuestion(FakeClient):
        def ask(self, conv_id, question, doc_ids=None):
            yield "trace", TRACE[0]
            st.stop()  # the page as it is while the question runs

    at = run(MidQuestion(key_source="ui"))
    assert len(at.segmented_control) == 1
    at.chat_input[0].set_value("q").run()
    assert not at.exception and not at.segmented_control
    assert "Answering your question" in texts(at)

    at = run(FakeClient(key_source="ui"))
    at.chat_input[0].set_value("q").run()
    assert len(at.segmented_control) == 1  # back once the answer is there


def test_quotes_are_in_a_closed_section_and_sources_are_not_repeated() -> None:
    cite = VERIFIED["citations"][0]
    reply = {**VERIFIED, "citations": [cite, {**cite, "quote": "Second quote."}]}
    at = run(FakeClient(key_source="ui", events=[("answer", reply)]))
    at.chat_input[0].set_value("q").run()
    [quotes] = [e for e in at.expander if e.label.startswith("Show quotes")]
    assert not quotes.proto.expanded
    assert any("Second quote" in c.value for c in quotes.caption)
    chips = "\n".join(m.value for m in at.markdown)
    assert chips.count(":gray-badge[:material/description: manual.docx") == 1


def test_the_trace_uses_plain_names_and_seconds() -> None:
    from app.ui.streamlit_app import trace_rows

    rows = trace_rows([*TRACE, {"node": "is_use", "decision": "useful", "reason": "r",
                                "duration_ms": 2.0, "tokens": 0, "cached": True}])  # fmt: skip
    assert rows[2] == {"Step": "Checking every claim against its source",
                       "Result": "fully supported", "Why": "r", "Time": "0.7 s",
                       "Tokens": 500}  # fmt: skip
    assert rows[3]["Time"] == "saved answer"


def test_the_sidebar_forms_are_open_only_when_needed() -> None:
    def is_open(at, start):
        [e] = [e for e in at.sidebar.expander if e.label.startswith(start)]
        return e.proto.expanded

    new = run(FakeClient(collections=[]))
    assert is_open(new, "Add an API key") and is_open(new, "New collection")
    ready = run(FakeClient(key_source="ui"))
    assert not is_open(ready, "Change the API key") and not is_open(ready, "New collection")


STARTERS = 3


def starters(at: AppTest) -> list:
    return [b for b in at.button if (b.key or "").startswith("starter_")]


def test_an_empty_chat_offers_questions_and_a_click_asks_one() -> None:
    client = Recording(key_source="ui")
    at = run(client)
    assert len(starters(at)) == STARTERS
    assert "Gemini requests" in texts(at)  # the cost is stated before the click
    assert not [c for c in client.calls if c[0] == "ask"]
    label = starters(at)[0].label
    starters(at)[0].click().run()
    assert [c[2] for c in client.calls if c[0] == "ask"] == [label]
    assert not starters(at)
    at.run()  # a rerun must not ask again
    assert len([c for c in client.calls if c[0] == "ask"]) == 1


def test_starter_questions_need_a_key_and_an_empty_chat() -> None:
    assert all(b.disabled for b in starters(run(Recording())))
    assert not starters(run(FeedbackClient()))  # this conversation has messages


def test_chat_icons_are_material_not_the_default_colours() -> None:
    at = run(FeedbackClient())
    assert [m.avatar for m in at.chat_message] == [":material/person:", ":material/fact_check:"]
