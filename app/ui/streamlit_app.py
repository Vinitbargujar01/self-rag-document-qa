"""The Streamlit UI (Phase 6, D-066). It talks only to the app's API (app/ui/client.py); it
never opens the stores and never keeps the API key: the key goes to the server in one request
and the form field is cleared.

Started by scripts/run_app.sh. Colors and UX rules from the ui-ux-pro-max design pass (D-067):
step-by-step progress, errors that stay on screen and say what to do, empty states with a next
step. Document and model text is always shown as plain text, never as markdown or HTML
(rule 19): an instruction or an image link inside a document cannot act.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from app.ui.client import ApiClient, ApiError, read_token  # noqa: E402

STEP_LABELS = {
    "condense": "Understanding the follow-up",
    "analyze_query": "Reading the question",
    "chat_answer": "Answering from the document list",
    "split_comparison": "Splitting the comparison",
    "retrieve": "Searching the documents",
    "is_relevant": "Checking which passages are relevant",
    "generate_from_context": "Writing an answer from the passages",
    "is_sup": "Checking every claim against its source",
    "revise_answer": "Fixing unsupported claims",
    "is_use": "Checking that the answer is useful",
    "rewrite_question": "Rewording the search",
    "fallback": "Keeping only what the documents support",
}
KIND_LABELS = {
    "verified": "Verified answer",
    "partial": "Partly verified answer",
    "not_found": "Not found in the documents",
    "timeout": "Took too long",
}
STYLE_PATH = Path(__file__).resolve().parent / "style.css"
LOGO_PATH = STYLE_PATH.with_name("logo.svg")
LOGO_ICON_PATH = STYLE_PATH.with_name("logo_icon.svg")  # shown while the sidebar is closed
_MD_SPECIAL = re.compile(r"([\\`*_{}\[\]()#+\-!|<>~=$])")  # $ would start math
_LIST_START = re.compile(r"^(\s*\d+)\.", re.MULTILINE)  # "1." would start a numbered list


def plain(text: str | None) -> str:
    """Text shown literally by st.markdown: every markdown character is escaped (rule 19)."""
    return _LIST_START.sub(r"\1\\.", _MD_SPECIAL.sub(r"\\\1", text or ""))


COLORS = {"green", "orange", "red", "blue", "violet", "gray", "primary"}


def badge(text: str | None, color: str, icon: str | None = None, limit: int = 48) -> str:
    """A colored badge as a markdown directive (what st.badge builds). The label is cut to
    `limit` characters and escaped with plain() (rule 19), so it can't close the badge or
    open a link, image or second badge."""
    if color not in COLORS:
        raise ValueError(f"unknown badge color {color!r}")
    text = text or ""
    short = text if len(text) <= limit else text[:limit] + "…"
    return f":{color}-badge[{icon + ' ' if icon else ''}{plain(short)}]"


def badge_row(*badges: str) -> None:
    st.markdown(" ".join(badges))


def inject_style() -> None:
    """The Clean Pro stylesheet (D-070). The only unsafe HTML in the UI: static file content,
    never document, model or server text."""
    st.markdown(f"<style>{STYLE_PATH.read_text('utf-8')}</style>", unsafe_allow_html=True)


# ---------------------------------------------------------------------- the client


def get_client():
    if "client" not in st.session_state:
        folder = Path(os.environ.get("SELFRAG_STORAGE_DIR", "appdata"))
        folder = folder if folder.is_absolute() else ROOT / folder
        url = os.environ.get("SELFRAG_API_URL", "http://127.0.0.1:8765")
        try:
            st.session_state["client"] = ApiClient(url, read_token(folder))
        except FileNotFoundError:
            return None
    return st.session_state["client"]


def hint(err: ApiError) -> str:
    """A plain message for an API error: what happened and what to do next. The server's
    text is escaped (it can quote a file name or a parser message, rule 19)."""
    err = ApiError(err.status, err.error, plain(err.message), err.provider_status)
    if err.error == "Timeout":
        return ("The app is still working on it. Wait a minute and refresh the page instead of "
                "clicking again (a second click can send more requests).")  # fmt: skip
    if err.status == 0:
        return "The app server is not running. Start the app with scripts/run_app.sh."
    if err.status == 428:
        return "Add an API key in the sidebar to ask questions or make summaries."
    if err.error == "DuplicateCollectionError":
        return f"{err.message}. Choose another name."
    if err.error == "DocumentNotReadyError":
        return "This document is not ready yet. Wait until its status is ready, then try again."
    if err.status == 409 and "summary" in err.message.lower():
        return err.message
    if err.status == 409 and "wait for it to finish" in err.message.lower():
        return err.message  # the server's text is already a whole instruction
    if err.status == 409 and "quick check" in err.message.lower():
        return f"{err.message} Wait for it to finish."
    if err.status == 409:
        return f"{err.message}. Wait for the running question to finish, then try again."
    if err.status == 429:
        return ("This key has reached its daily limit (it resets at midnight Pacific time). "
                "Change the key in the sidebar or try again tomorrow.")  # fmt: skip
    if err.error == "ProviderUnreachableError":
        return "The app could not reach Google. Check your internet connection and try again."
    if err.status == 503:
        return f"Google is busy right now ({err.message}). Try again in a few minutes."
    if err.status == 502 and err.provider_status in (400, 401, 403):
        return (
            f"Google refused the request with this key ({err.message}). "
            "Change the key in the sidebar."
        )
    if err.status == 502:
        return f"Google refused the request: {err.message}"
    if err.status == 404:
        return "That item no longer exists. Refresh the page."
    return err.message


# ---------------------------------------------------------------------- sidebar


TAGLINE = "Every answer is checked against your files before you see it, with sources."


def key_panel(client, key: dict):
    """Status always visible; the form is open only while there is no key (D-081)."""
    st.sidebar.header("API key")
    source, kid = key.get("source"), key.get("key_id")
    st.sidebar.markdown(
        badge("Key active", "green", ":material/key:")
        if source in ("ui", "env")
        else badge("No key yet", "orange", ":material/key_off:")
    )
    if source == "ui":
        st.sidebar.markdown(f"Using your key (id `{kid}`).")
    elif source == "env":
        st.sidebar.markdown(f"Using the key from .env (id `{kid}`).")
    else:
        st.sidebar.caption("No API key yet. Add one to ask questions.")
    usage_slot = st.sidebar.container()  # filled at the end of the run (show_usage)
    has_key = source in ("ui", "env")
    with st.sidebar.expander(
        "Change the API key" if has_key else "Add an API key", expanded=not has_key
    ):
        with st.form("key_form", clear_on_submit=True, border=False):
            st.text_input(
                "Gemini API key", type="password", key="api_key_input",
                help="Checked with Google before use; kept only in the app server's memory.",
            )  # fmt: skip
            st.form_submit_button("Check and use", on_click=send_key, args=(client,))
        st.caption(
            "Each key gets its own daily budget. Two keys share Google's limit "
            "unless they come from a different Google project."
        )
    if st.session_state.pop("key_ok", None):
        st.sidebar.success(f"The key works and is now in use (id {key.get('key_id')}).")
    if st.session_state.get("key_error"):
        st.sidebar.error(st.session_state["key_error"])
    if key.get("source") == "ui" and st.sidebar.button("Remove my key", key="remove_key"):
        try:
            client.remove_key()
            st.rerun()
        except ApiError as err:
            st.sidebar.error(hint(err))
    return usage_slot


def show_usage(client, slot) -> None:
    """Today's requests on the key in use, read after any question this run asked."""
    try:
        usage = client.usage()
        if usage["key"].get("source") != "none":
            for row in usage["models"]:
                slot.caption(
                    f"Requests today on this key: {row['requests_today']} of {row['budget']}"
                )
                slot.progress(min(row["requests_today"] / max(row["budget"], 1), 1.0))
    except ApiError as err:
        slot.caption(hint(err))


def send_key(client) -> None:
    """Form callback: send the key to the server, then blank the field, so the key never
    stays in this process's session state (not even when the check fails)."""
    entered = st.session_state.get("api_key_input") or ""
    st.session_state["api_key_input"] = ""
    st.session_state["rerun_after_key"] = True  # drop Streamlit's copy of the field too
    if not entered.strip():
        st.session_state["key_error"] = "Paste a key first."
        return
    try:
        client.set_key(entered)
        st.session_state.pop("key_error", None)
        st.session_state["key_ok"] = True
    except ApiError as err:
        st.session_state["key_error"] = (
            f"Google refused this key: {err.message}"
            if err.error == "KeyCheckFailed"  # KeyTooShort never reached Google (D-079)
            else hint(err)
        )


def collection_picker(client) -> dict | None:
    st.sidebar.header("Collection")
    collections = client.collections()
    chosen = None
    pending = st.session_state.pop("pending_collection", None)
    if collections:
        names = [c["name"] for c in collections]
        ids = [c["id"] for c in collections]
        if pending in ids:  # select a collection just created (before the widget exists)
            st.session_state["collection_idx"] = ids.index(pending)
            st.session_state.pop("view", None)  # a new collection opens on Documents
        elif st.session_state.get("collection_idx", 0) >= len(ids):
            st.session_state["collection_idx"] = 0
        index = st.sidebar.selectbox(
            "Collection", range(len(names)), format_func=lambda i: names[i], key="collection_idx"
        )
        chosen = collections[index]
    with (
        st.sidebar.expander("New collection", expanded=not collections),
        st.form("new_collection", clear_on_submit=True, border=False),
    ):
        name = st.text_input("New collection name", key="new_collection_name")
        created = st.form_submit_button("Create")
    if created:
        if not name.strip():
            st.sidebar.warning("Type a name for the new collection first.")
        else:
            try:
                st.session_state["pending_collection"] = client.create_collection(name.strip())[
                    "id"
                ]
                st.rerun()
            except ApiError as err:
                st.sidebar.error(hint(err))
    return chosen


# ---------------------------------------------------------------------- documents


def summary_label(doc: dict) -> str:
    status = doc.get("summary_status")
    if status == "done":
        return "summary ready"
    if status == "skipped":
        return "summary not made yet"
    if status == "pending":
        return "summary waiting"
    return f"summary {status}"


FILE_ICONS = {".pdf": ":material/picture_as_pdf:", ".docx": ":material/description:",
              ".txt": ":material/article:", ".md": ":material/article:"}  # fmt: skip
STATUS_BADGES = {
    "ready": ("green", ":material/check_circle:"),
    "failed": ("red", ":material/error:"),
}
SUMMARY_COLORS = {"done": "green", "skipped": "orange", "failed": "red"}


def file_icon(file_name: str) -> str:
    return FILE_ICONS.get(Path(file_name).suffix.lower(), ":material/draft:")


def doc_badges(doc: dict) -> list[str]:
    """Status and summary as colored badges (Clean Pro, D-070)."""
    status = doc.get("status") or ""
    color, icon = STATUS_BADGES.get(status, ("blue", ":material/hourglass_top:"))
    summary = summary_label(doc)
    return [badge(status.capitalize(), color, icon),
            badge(summary[:1].upper() + summary[1:],
                  SUMMARY_COLORS.get(doc.get("summary_status") or "", "gray"))]  # fmt: skip


def report_lines(report: dict) -> list[str]:
    """A document's report as short plain lines (not raw JSON)."""
    lines = [f"Status: {report.get('status')}", f"Parts: {report.get('chunks')}"]
    if report.get("pages") is not None:
        lines.append(f"Pages: {report['pages']}")
    lines.append("Summary: " + summary_label(report).removeprefix("summary "))
    if report.get("summary_error") and report.get("summary_error") != "not requested":
        lines.append(f"Summary problem: {report['summary_error']}")
    for note in report.get("validation_notes") or []:
        lines.append(f"Note: {note}")
    return lines


def upload_files(client, cid: str, files) -> tuple[list[tuple[str, str]], int]:
    """Send each file; returns ([(kind, message)], number accepted)."""
    notes, ok = [], 0
    for f in files:
        try:
            result = client.upload(cid, f.name, f.getvalue())
            note = "already in this collection" if result["status"] == "duplicate" else "processing"
            notes.append(("success", f"{plain(f.name)}: {note}"))
            ok += 1
        except ApiError as err:
            notes.append(("error", f"{plain(f.name)}: {hint(err)}"))
    return notes, ok


def running_note(slot, what: str) -> None:
    """Takes a pressed button's place while its requests run. A second press would restart the
    page: the first result would be lost after its requests were spent (D-082)."""
    slot.info(f"{what} Don't click anything else on this page until it is done, "
              "or the result is lost.", icon=":material/hourglass_top:")  # fmt: skip


def documents_view(client, collection: dict, docs: list[dict], has_key: bool) -> None:
    cid = collection["id"]
    stats_row(docs)
    if note := st.session_state.pop("doc_note", None):
        st.success(note)
    for kind, text in st.session_state.pop("upload_notes", []):
        (st.success if kind == "success" else st.error)(text)
    st.session_state.setdefault("upload_round", 0)
    files = st.file_uploader(
        "Add PDF, Word, text or Markdown files", type=["pdf", "docx", "txt", "md"],
        accept_multiple_files=True, key=f"uploads_{st.session_state['upload_round']}",
    )  # fmt: skip
    if files and st.button("Upload", key="upload_button", type="primary"):
        notes, ok = upload_files(client, cid, files)
        if ok:  # a fresh, empty upload box, so a second click cannot send the files again
            st.session_state["upload_notes"] = notes
            st.session_state["upload_round"] += 1
            st.rerun()
        for kind, text in notes:
            (st.success if kind == "success" else st.error)(text)
    st.button("Refresh status", key="refresh_docs")
    if not docs:
        st.info("No documents yet. Add files above; they are searchable as soon as they are ready.")
        return
    for doc in docs:
        parts = f"{doc['chunks']} part" + ("" if doc["chunks"] == 1 else "s")
        title = f"{doc['file_name']} — {doc['status']}, {parts}, {summary_label(doc)}"
        with st.expander(plain(title), icon=file_icon(doc["file_name"])):
            badge_row(*doc_badges(doc))
            if doc.get("error"):
                st.error(plain(doc["error"]))
            report = client.report(doc["id"])
            for line in report_lines(report):
                st.markdown(plain(line))
            if doc["status"] == "ready" and doc.get("summary_status") != "done":
                most = client.summary_estimate(doc["id"])["max_requests"]
                slot = st.empty()
                if slot.button(
                    f"Summarize (at most {most} requests)", key=f"summarize_{doc['id']}",
                    disabled=not has_key,
                    help=None if has_key else "Add an API key first.",
                ):  # fmt: skip
                    running_note(slot, "Making the summary.")
                    try:
                        with st.spinner("Summarizing..."):
                            done = client.summarize(doc["id"])["summary_status"]
                        name = plain(doc["file_name"])
                        if done == "done":
                            st.session_state["doc_note"] = f"{name}: summary done."
                        else:  # an HTTP 200 whose summary was not made (D-082)
                            why = client.report(doc["id"]).get("summary_error") or done
                            note = (f"{name}: the summary was not made ({plain(why)}). "
                                    "Press Summarize again to retry.")  # fmt: skip
                            st.session_state["upload_notes"] = [("error", note)]
                    except ApiError as err:
                        note = f"{plain(doc['file_name'])}: {hint(err)}"
                        st.session_state["upload_notes"] = [("error", note)]
                    st.rerun()  # shows the result and brings the button back
            quick_check_panel(client, doc, has_key)
            confirm = st.checkbox("Yes, delete this document", key=f"confirm_{doc['id']}")
            if st.button("Delete", key=f"delete_{doc['id']}"):
                if not confirm:
                    st.warning("Tick the box above to confirm the delete.")
                else:
                    try:
                        client.delete_document(doc["id"])
                        st.session_state["doc_note"] = f"Deleted {plain(doc['file_name'])}."
                        st.rerun()
                    except ApiError as err:
                        st.error(hint(err))


OUTCOME_ICONS = {
    "answered": ":material/check_circle:",
    "partly answered": ":material/rule:",
    "not found": ":material/search_off:",
    "error": ":material/error:",
}


def quick_check_panel(client, doc: dict, has_key: bool) -> None:
    """Phase 8 (D-073): write a few test questions from the document's summary, answer them
    through the normal pipeline and show how each went. The button states the most it can
    cost, like Summarize; pressing it is the confirmation."""
    if doc["status"] != "ready":
        return
    if doc.get("summary_status") != "done":
        st.caption("Quick check needs a summary. Make the summary first.")
        return
    est = client.quick_check_estimate(doc["id"])
    rows_key, error_key = f"qc_rows_{doc['id']}", f"qc_error_{doc['id']}"
    slot = st.empty()
    if slot.button(
        f"Quick check (at most {est['max_requests']} requests, about {est['typical_requests']})",
        key=f"quickcheck_{doc['id']}", disabled=not has_key,
        help=None if has_key else "Add an API key first.",
    ):  # fmt: skip
        running_note(slot, "Running the quick check. This can take a few minutes.")
        st.session_state.pop(rows_key, None)  # never an older result next to a new error
        try:
            with st.spinner("Writing test questions and answering them..."):
                st.session_state[rows_key] = client.quick_check(doc["id"])["rows"]
        except ApiError as err:
            st.session_state[error_key] = hint(err)
        st.rerun()  # shows the result and brings the button back
    if error := st.session_state.pop(error_key, None):
        st.error(error)
    rows = st.session_state.get(rows_key)
    if rows is not None and not rows:
        st.info("No test questions could be written for this document.")
    for row in rows or []:
        st.markdown(f"{OUTCOME_ICONS.get(row['outcome'], ':material/help:')} "
                    f"**{row['outcome']}** — {plain(row['question'])}")  # fmt: skip
        if row.get("hint"):
            st.caption(plain(row["hint"]))
        st.caption(plain(row["answer"]))


# ---------------------------------------------------------------------- chat


AVATARS = {"user": ":material/person:", "assistant": ":material/fact_check:"}
KIND_BADGES = {
    "verified": ("green", ":material/verified:"),
    "partial": ("orange", ":material/rule:"),
    "not_found": ("gray", ":material/search_off:"),
    "timeout": ("orange", ":material/hourglass_top:"),
}


def _place(locator: str | None) -> str:
    """'[manual.docx, § Troubleshooting]' -> 'manual.docx, § Troubleshooting'."""
    text = (locator or "").strip()
    return text[1:-1] if text.startswith("[") and text.endswith("]") else text


def trace_rows(trace: list[dict]) -> list[dict]:
    """The reflection trace as table rows a reader can follow (D-081): plain step names and
    seconds. A cached step says so; a rate-limit wait has its own message above the table."""
    return [
        {
            "Step": STEP_LABELS.get(e["node"], e["node"]),
            "Result": str(e.get("decision") or "").replace("_", " "),
            "Why": e.get("reason"),
            "Time": "saved answer"
            if e.get("cached")
            else f"{(e.get('duration_ms') or 0) / 1000:.1f} s",
            "Tokens": e.get("tokens"),
        }
        for e in trace
    ]


def source_chips(citations: list[dict]) -> list[str]:
    """One badge per different source; a deleted document's source says so (rule 19: escaped)."""
    chips = []
    for c in citations:
        place = _place(c.get("locator")) or c.get("file_name") or ""
        if c.get("deleted"):
            chips.append(badge(f"{place} · document deleted", "red", ":material/link_off:", 64))
        else:
            chips.append(badge(place, "gray", ":material/description:", 64))
    return list(dict.fromkeys(chips))


FEEDBACK_INDEX = {"up": 1, "down": 0}  # st.feedback("thumbs") returns 1 for up, 0 for down
FEEDBACK_VALUE = {1: "up", 0: "down"}


def save_feedback(client, message_id: str, key: str, previous: int | None = None) -> None:
    """The thumbs control changed: store the value (None when it was cleared) with the answer.
    When the save fails the control goes back to `previous`, the stored value, so it never shows
    a thumb that was not saved (D-076)."""
    value = FEEDBACK_VALUE.get(st.session_state.get(key))
    try:
        client.set_feedback(message_id, value)
    except ApiError as err:
        st.session_state[key] = previous
        st.toast(f"Could not save your feedback: {hint(err)}", icon=":material/error:")


def show_answer(reply: dict, client=None) -> None:
    """The answer card (Clean Pro, D-070): kind and confidence badges, the answer, source
    chips, then the quotes and the reflection trace in closed sections; with a client and a
    stored message id, a thumbs up or down saved with the answer (Phase 8, D-075)."""
    kind = reply.get("answer_kind")
    label = KIND_LABELS.get(kind, "Answer from the document list")
    color, icon = KIND_BADGES.get(kind, ("blue", ":material/list:"))
    confidence = reply.get("confidence")
    with st.container(border=True):
        badges = [badge(label, color, icon)]
        if confidence:
            badges.append(badge(f"Confidence: {confidence}", "violet"))
        badge_row(*badges)
        st.markdown(plain(reply.get("answer") or reply.get("content")))
        citations = reply.get("citations") or []
        if citations:
            st.caption("Sources")
            badge_row(*source_chips(citations))
        quoted = [c for c in citations if not c.get("deleted") and c.get("quote")]
        if quoted:
            with st.expander(f"Show quotes ({len(quoted)})", icon=":material/format_quote:"):
                for c in quoted:
                    st.caption(plain(f'{_place(c.get("locator"))} — "{c["quote"]}"'))
        trace = reply.get("trace") or []
        for e in [e for e in trace if (e.get("waited_s") or 0) > 0]:
            st.info(f"A rate limit slowed '{STEP_LABELS.get(e['node'], e['node'])}' by "
                    f"{e['waited_s']:.1f} s.")  # fmt: skip
        if trace:
            with st.expander("Reflection trace", icon=":material/account_tree:"):
                st.dataframe(
                    trace_rows(trace),
                    hide_index=True,
                    column_config={
                        "Step": st.column_config.TextColumn(width=242),
                        "Result": st.column_config.TextColumn(width=125),
                        "Why": st.column_config.TextColumn(width=248),
                        "Time": st.column_config.TextColumn(width=95),
                        "Tokens": st.column_config.NumberColumn(width=70),
                    },
                )
        message_id = reply.get("id") or reply.get("message_id")
        if client is not None and message_id:
            key = f"feedback_{message_id}"
            stored = FEEDBACK_INDEX.get(reply.get("feedback"))
            st.feedback(
                "thumbs", key=key, default=stored,
                on_change=save_feedback, args=(client, message_id, key, stored),
            )  # fmt: skip


STARTERS = (  # for any documents (rule 14)
    "Which documents are in this collection?",
    "What are the main points of these documents?",
    "Which important dates and numbers do the documents mention?",
)


def ask_starter(text: str) -> None:
    st.session_state["starter"] = text


def starter_questions(has_key: bool) -> None:
    """Three questions for an empty chat; a click asks one, so the cost is stated first."""
    st.markdown("**Not sure where to start? Try one of these.**")
    for i, text in enumerate(STARTERS):  # one per line: side by side the text is cut off
        st.button(
            text, key=f"starter_{i}", on_click=ask_starter, args=(text,), disabled=not has_key,
            help=None if has_key else "Add an API key first.",
        )  # fmt: skip
    st.caption("A click asks the question right away. A question usually takes about 5 "
               "Gemini requests, sometimes more.")  # fmt: skip


def chat_view(client, collection: dict, all_docs: list[dict], has_key: bool) -> None:
    cid = collection["id"]
    convs = client.conversations(cid)
    options = [""] + [c["id"] for c in convs]  # "" = new; Streamlit shows None as "no choice"
    titles = {c["id"]: c["title"] for c in convs}
    pending = st.session_state.pop("pending_conversation", None)
    if pending is not None and pending in options:  # the conversation a question just started
        st.session_state["conversation"] = pending
    elif "conversation" not in st.session_state or st.session_state["conversation"] not in options:
        st.session_state["conversation"] = options[1] if convs else ""
    left, right = st.columns(2)
    conv_id = left.selectbox(
        "Conversation", options, key="conversation",
        format_func=lambda c: titles.get(c, c) if c else "New conversation",
    )  # fmt: skip
    removed = next((c.get("removed_answers", 0) for c in convs if c["id"] == conv_id), 0)
    if removed:  # D-075: answers whose source document was deleted are gone, and we say so
        st.info(f"{removed} answer{'s' if removed != 1 else ''} removed: their source was deleted.")
    docs = [d for d in all_docs if d["status"] == "ready"]
    names = {d["id"]: d["file_name"] for d in docs}
    if "doc_filter" in st.session_state:  # drop documents deleted or of another collection
        st.session_state["doc_filter"] = [d for d in st.session_state["doc_filter"] if d in names]
    picked = right.multiselect(
        "Documents to search", list(names), placeholder="All documents",
        format_func=lambda d: names[d], key="doc_filter",
    )  # fmt: skip
    turns = client.messages(conv_id) if conv_id else []
    for turn in turns:
        with st.chat_message(turn["role"], avatar=AVATARS.get(turn["role"])):
            if turn["role"] == "user":
                st.markdown(plain(turn["content"]))
            else:
                show_answer(turn, client)
    if not docs:
        st.info("No document is ready yet. Add one under Documents, then ask about it here.")
    elif not turns and not is_asking():
        starter_questions(has_key)
    question = st.chat_input(
        "Ask about your documents" if has_key else "Add an API key in the sidebar to ask",
        disabled=not has_key, key="question",
    ) or st.session_state.pop("starter", None)  # fmt: skip
    if not question:
        return
    with st.chat_message("user", avatar=AVATARS["user"]):
        st.markdown(plain(question))
    try:
        if not conv_id:
            conv_id = client.start_conversation(cid, question)["id"]
            st.session_state["pending_conversation"] = conv_id  # follow-ups stay in it
        with st.chat_message("assistant", avatar=AVATARS["assistant"]):
            status = st.status("Checking your documents...", expanded=True)
            reply, step, stopped = None, 0, False
            for kind, payload in client.ask(conv_id, question, picked or None):
                if kind == "trace":
                    step += 1
                    label = STEP_LABELS.get(payload["node"], payload["node"])
                    status.write(f"Step {step}: {label}")
                    status.update(label=f"Step {step}: {label}...")
                elif kind == "answer":
                    reply = payload
                elif kind == "error":
                    stopped = True
                    status.update(label="Stopped", state="error")
                    st.error(hint(ApiError(payload.get("status", 500), payload.get("error", ""),
                                           payload.get("message", ""),
                                           payload.get("provider_status"))))  # fmt: skip
            if reply is not None:
                status.update(label=f"Done in {step} steps", state="complete", expanded=False)
                show_answer(reply, client)
            elif not stopped:
                status.update(label="Stopped", state="error")
                st.error("The answer did not arrive. Try the question again.")
    except ApiError as err:
        st.error(hint(err))


# ---------------------------------------------------------------------- page


def main() -> None:
    try:
        app_page()
    finally:  # a starter that could not be asked must not be asked by a later click (D-082)
        st.session_state.pop("starter", None)


def app_page() -> None:
    st.set_page_config(page_title="Self-RAG documents", layout="wide")
    inject_style()
    st.logo(str(LOGO_PATH), size="large", icon_image=str(LOGO_ICON_PATH))
    st.title("Ask your documents")
    st.caption(TAGLINE)
    client = get_client()
    if client is None:
        st.error("The app server has not started yet (no token in the app folder).")
        st.markdown("Start the app with `scripts/run_app.sh`.")
        return
    if st.session_state.pop("rerun_after_key", False):
        st.rerun()  # one more run, so no copy of the key field survives in this process
    try:
        client.health()
    except ApiError as err:
        st.error(hint(err))
        st.markdown("Start the app with `scripts/run_app.sh`, then reload this page.")
        return
    try:
        page(client)
    except ApiError as err:  # e.g. a document deleted in another tab, or the server stopped
        st.error(hint(err))


def stats_row(docs: list[dict]) -> None:
    """Three cards at the top of Documents: documents, searchable parts, documents ready."""
    values = [("Documents", len(docs), ":material/description:"),
              ("Searchable parts", sum(d.get("chunks") or 0 for d in docs), ":material/segment:"),
              ("Ready", sum(d.get("status") == "ready" for d in docs),
               ":material/check_circle:")]  # fmt: skip
    for column, (label, value, icon) in zip(st.columns(3), values, strict=True):
        column.metric(label, value, border=True, icon=icon)


VIEWS = {"Chat": ":material/forum: Chat", "Documents": ":material/folder_open: Documents"}


def is_asking() -> bool:
    """This run answers a question (typed, or a starter that was clicked)."""
    return bool(st.session_state.get("question") or st.session_state.get("starter"))


def keep_view() -> None:
    """A click on the selected view clears the control; put the view back."""
    if st.session_state.get("view") is None:
        st.session_state["view"] = st.session_state.get("last_view", "Chat")


def view_switch(slot) -> None:
    slot.segmented_control(
        "View", list(VIEWS), format_func=VIEWS.get, key="view",
        on_change=keep_view, label_visibility="collapsed",
    )  # fmt: skip


def collection_page(client, collection: dict, has_key: bool) -> None:
    """Chat or Documents (D-081). A switch and not st.tabs, because Streamlit pins the question
    box to the bottom only outside containers. The switch reruns the page, which would stop a
    running question after its requests were spent, so it is hidden until the answer is there."""
    for name in ("view", "conversation", "doc_filter"):  # Streamlit forgets a widget not shown
        if name in st.session_state:
            st.session_state[name] = st.session_state[name]
    docs = client.documents(collection["id"])
    if st.session_state.get("view") not in VIEWS:
        ready = any(d["status"] == "ready" for d in docs)
        st.session_state["view"] = "Chat" if ready else "Documents"
    view = st.session_state["last_view"] = st.session_state["view"]
    slot = st.empty()
    if view == "Documents":
        view_switch(slot)
        documents_view(client, collection, docs, has_key)
        return
    asking = is_asking()
    if asking:
        slot.caption("Answering your question. Documents is available again when it is done.")
    else:
        view_switch(slot)
    try:
        chat_view(client, collection, docs, has_key)
    except ApiError as err:
        st.error(hint(err))
    if asking:
        view_switch(slot)


def page(client) -> None:
    collection = collection_picker(client)
    usage_slot = key_panel(client, client.key_status())
    has_key = client.key_status().get("source") != "none"
    if collection is None:
        st.markdown("**Getting started**")
        steps = [
            (":material/key:", "Add your API key", "In the sidebar; kept in memory only."),
            (":material/create_new_folder:", "Choose or create a collection", "In the sidebar."),
            (":material/upload_file:", "Upload documents", "PDF, Word, text or Markdown."),
            (":material/forum:", "Ask questions", "Answers come with their sources."),
        ]
        for column, (icon, title, text) in zip(st.columns(len(steps)), steps, strict=True):
            with column.container(border=True):
                st.markdown(f"{icon} **{title}**")
                st.caption(text)
        st.info("Create a collection in the sidebar to begin.")
    else:
        collection_page(client, collection, has_key)
    show_usage(client, usage_slot)


if __name__ == "__main__":  # Streamlit runs the script as __main__; tests import the helpers
    main()
