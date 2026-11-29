# UI redesign "Clean Pro": Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:executing-plans (inline), superpowers:test-driven-development for every code step, superpowers:requesting-code-review once at the end (Task 6), superpowers:verification-before-completion before every "done". Steps use `- [ ]`. No code, branch or commit until the owner approves.

**Goal:** make the Streamlit app look polished and modern enough for a portfolio or LinkedIn post, in the owner's chosen style **B · Clean Pro** (bright, crisp, indigo accents; mockup `scratchpad/ui-mockups/styles.html`), with every feature and safety rule unchanged.

**Architecture:**
- **Clean Pro palette** in `.streamlit/config.toml`.
- **One local stylesheet** `app/ui/style.css`, injected once per run. It is the only
  `unsafe_allow_html` in the app, and its content is static, from the file.
- **A reworked layout built from native Streamlit 1.67 parts** (checked in the installed
  package, 2026-11-29):
  - `st.metric(border=True)` stat cards;
  - `st.container(border=True)` answer card;
  - `st.expander(..., icon=)`;
  - Material icons `:material/…:`, bundled locally (`streamlit/static/.../MaterialSymbols-Rounded.woff2`, so no web load);
  - colored badges through the markdown badge directive `:green-badge[…]`, which is exactly
    what `st.badge` builds.
- **Badge and chip text** goes through one helper that escapes it with the existing `plain()`.
  So no hand-made HTML touches document or model text.

**Tech stack:** Streamlit 1.67.0 (installed), pytest with Streamlit AppTest. No new library, no web font, nothing loaded from the internet.

**Spec / decisions:** SPEC.md rule 19 (document and model text shown as plain text); D-066 (UI); D-067 (ui-ux-pro-max, theme only), which **D-070** lifts for this style.

## Context
The owner finds the current UI "cheap" and wants it to "look attractive, fascinating and grab
attention", because it will be shown on a **portfolio or LinkedIn post** (2026-11-29). The
owner's choices:
1. **Style B · Clean Pro**, picked from three browser mockups.
2. **Approach 1:** a stylesheet plus a reworked layout, still in Streamlit. This lifts D-067's
   "theme colours only".
3. **A ui-ux-pro-max design pass**, run with output to the terminal only. Adopted from it:
   - icons instead of emoji;
   - 150–300 ms hover transitions;
   - a visible 2 px focus outline;
   - text contrast of at least 4.5:1;
   - `prefers-reduced-motion` respected;
   - compact labels that don't wrap.

   Not adopted: its purple palette (the owner chose indigo) and Google web fonts (no web loads).

This work is separate from Phase 7:
- its own branch, `ui-clean-pro`, from `main`;
- it touches only `app/ui/streamlit_app.py`, the new `app/ui/style.css`,
  `.streamlit/config.toml`, the UI tests and the docs;
- 0 Gemini requests;
- no change to any answer or measurement.

The Phase 7 branch doesn't touch these files, so the two merge without conflict.

## Design (page, top to bottom)
| Area | Today | Clean Pro |
|---|---|---|
| **Sidebar** | "API key" header, warning box | Brand line **:material/auto_awesome: Self-RAG**. A key-status badge: `:green-badge[Key active]` / `:orange-badge[No key yet]`. The existing sentences ("Using your key (id `…`).", "No API key yet. Add one to ask questions.") stay below it. The form, Remove and the usage caption are unchanged. |
| **Header** | `st.title` | The same title text, plus an indigo tagline: "Every answer is checked against your files before you see it, with sources." |
| **Stats row** | none | 3 bordered `st.metric` cards: **Documents**, **Searchable parts**, **Ready**. Only when a collection is chosen. |
| **Tabs** | "Documents", "Chat" | ":material/folder_open: Documents", ":material/forum: Chat". |
| **Documents** | plain expanders | The same expander label text, with an icon by type: pdf `:material/picture_as_pdf:`, docx `:material/description:`, txt/md `:material/article:`. Inside: one badge row (status: green Ready / blue Processing / red Failed; summary: green ready / orange not made yet / gray waiting), then the report lines. Buttons are unchanged. |
| **Chat answer** | bold label, text, plain sources, table | One bordered card: a badge row (`:green-badge[✓ Verified answer]` / orange "Partly verified answer" / gray "Not found in the documents", plus a violet "Confidence: medium"); the answer text (`plain`); source chips as gray badges with a document icon ("file · locator", or "file · document deleted"); the steps as small gray badges; the "Reflection trace" expander with its table, unchanged. |
| **Empty state** | markdown list | 3 bordered step cards (Add your key → Upload → Ask), with the existing four-step text kept. |

**Stylesheet (`style.css`):**
- page max width;
- header weight;
- card radius 12 px, soft shadow, and a hover shadow with `transition: box-shadow .2s, transform .2s`;
- indigo primary buttons;
- `:focus-visible { outline: 2px solid #4F46E5; outline-offset: 2px }`;
- `@media (prefers-reduced-motion: reduce) { * { transition: none !important } }`.

Selectors use Streamlit's `data-testid` attributes (`stSidebar`, `stMetric`, `stExpander`,
`stVerticalBlockBorderWrapper`, `stChatMessage`, `stButton`). They are pinned to 1.67: a
Streamlit upgrade may need a CSS check, which is recorded in D-070.

**Theme (`config.toml`):**

| Setting | Colour |
|---|---|
| `primaryColor` | `#4F46E5` |
| `backgroundColor` | `#FFFFFF` |
| `secondaryBackgroundColor` | `#F8FAFC` |
| `textColor` | `#0F172A` |
| font | `"sans serif"` (system) |

The badge colours are Streamlit's own, derived from this theme.

## Global Constraints
- **Rule 19:**
  - every piece of document, model or server text is escaped with `plain()`, including inside
    badge labels (`plain` escapes `[` `]`, so a label can't end the directive early);
  - `unsafe_allow_html=True` appears exactly once, in `inject_style()`, with static file
    content.
- **No web loads:**
  - no `@import` and no `url(…http…)` in the CSS;
  - icons are the bundled Material Symbols;
  - the font is the system stack.
- **Every existing behaviour is kept:** key handling, Remove, the upload round, delete
  confirmation, the Summarize maximum, follow-ups, error hints, the usage count after a question.
  The **31 UI tests stay green**, except where a task names a deliberate label change.
- No new library. SPEC.md is unchanged. **D-070** records the owner lifting D-067's theme-only
  limit for Clean Pro, plus the CSS selectors' version pin.
- Before every commit: stage, show `git status --short` and the staged list, then wait. Merge
  with `--no-ff` only after the owner approves.

## Review Focus (each line has its test in the named task)
1. **Malicious text in a badge or chip** (`<img src=x onerror=…>`, `![p](http://h)`, `x] :red-badge[fake`, `$5`, `1. item`) is shown literally and can't open a second badge (Task 2).
2. **The stylesheet loads nothing from the web** and is the only unsafe HTML (Task 1).
3. **Readable colours:** text and primary on both backgrounds are at least 4.5:1 (Task 1).
4. **A long file name or locator in a chip** is cut to 48 characters plus "…", and the full
   text stays in the expander label or source quote (Task 2).
5. **Existing flows still work:** key form clears, follow-ups, delete confirmation, upload
   round. Covered by the full UI suite after every task.

---

### Task 0: Branch, plan, decision
- [ ] `git checkout -b ui-clean-pro main`.
- [ ] Copy this plan to `docs/plans/ui-clean-pro.md`. Add D-070 to `docs/decisions.md`.
- [ ] Ledger: `.superpowers/sdd/ui-clean-pro/progress.md`.
- [ ] Baseline: full suite (expected `1235 passed, 2 deselected` on `main`), ruff, `check_spec.py`.

### Task 1: Theme, stylesheet and loader
**Files:**
- Modify: `.streamlit/config.toml`
- Create: `app/ui/style.css`
- Modify: `app/ui/streamlit_app.py` (`STYLE_PATH`, `inject_style()`, called in `main()` right after `set_page_config`)
- Test: `tests/unit/test_ui_theme.py`, `tests/unit/test_ui_app.py`

- [ ] **Tests:**
  - `test_theme_is_clean_pro`: primary `#4F46E5`, background `#FFFFFF`, secondary `#F8FAFC`,
    text `#0F172A`;
  - the existing `test_theme_text_is_readable_on_every_background` stays (4.5:1) and must pass
    with the new colours;
  - `test_primary_is_readable_on_both_backgrounds`;
  - `test_the_stylesheet_loads_nothing_from_the_web` (no `@import`, no `http`);
  - `test_the_stylesheet_respects_reduced_motion_and_shows_focus` (`prefers-reduced-motion`,
    `focus-visible`);
  - `test_unsafe_html_is_used_only_for_the_stylesheet`: a source scan of
    `streamlit_app.py` finds exactly one `unsafe_allow_html=True`, inside `inject_style`.
- [ ] RED, then implement, then GREEN; then the full UI suite.

### Task 2: Badge helpers
**Files:** Modify `app/ui/streamlit_app.py`. Test: `tests/unit/test_ui_app.py`.

**Interfaces (produces):**
- `COLORS = {"green", "orange", "red", "blue", "violet", "gray", "primary"}`;
- `badge(text: str, color: str, icon: str | None = None, limit: int = 48) -> str`, which
  returns `f":{color}-badge[{icon + ' ' if icon else ''}{plain(short)}]"`, where `short` is the
  text cut to `limit` characters plus "…". An unknown colour raises ValueError;
- `badge_row(*badges: str) -> None`, which calls `st.markdown(" ".join(badges))`.

- [ ] **Tests:**
  - `test_badges_escape_document_text`: for each malicious string, the label is `plain()`-escaped,
    and the only `-badge[` in the output is the one the helper opened;
  - `test_long_labels_are_cut_with_an_ellipsis` (48 characters plus "…");
  - `test_badge_rejects_unknown_colors`.
- [ ] RED, then implement, then GREEN.

### Task 3: Header, sidebar, stats, empty state
**Files:** Modify `app/ui/streamlit_app.py`. Test: `tests/unit/test_ui_app.py`.

- [ ] Header tagline; sidebar brand line and key badge, with the existing sentences kept;
  `stats_row(docs)` with 3 bordered metrics; 3 empty-state step cards, with the four-step text
  kept.
- [ ] **Tests:**
  - `test_stats_row_counts_documents_parts_and_ready` (`at.metric`: Documents 1, Searchable
    parts 5, Ready 1 from the fake client);
  - `test_the_key_status_is_a_badge` (`:green-badge[` with a key, `:orange-badge[` without).
- [ ] RED, then implement, then GREEN; then the full UI suite.

### Task 4: Documents
**Files:** Modify `app/ui/streamlit_app.py`. Test: `tests/unit/test_ui_app.py`.

- [ ] `file_icon(file_name)`; each expander gets `icon=file_icon(...)`, with the label text
  unchanged; inside, `badge_row(status badge, summary badge)` before the report lines.
- [ ] **Tests:**
  - `test_documents_show_status_badges` (`:green-badge[Ready]`, `:orange-badge[Summary not made yet]`);
  - `test_file_icons_by_type` (pdf, docx, txt and md map to the planned icons).
- [ ] RED, then implement, then GREEN.

### Task 5: Chat answer card
**Files:** Modify `app/ui/streamlit_app.py`. Test: `tests/unit/test_ui_app.py`.

- [ ] **`show_answer` inside `st.container(border=True)`:**
  - a kind and confidence badge row;
  - `st.markdown(plain(answer))`;
  - a source chip row (`badge(f"{file} · {locator}", "gray", ":material/description:")`, or
    "… · document deleted");
  - the step badges;
  - the rate-limit notice and the trace expander, unchanged.
- [ ] **Deliberate label change:** `**Verified answer** · confidence: medium` becomes badges.
  The tests that read it (`test_a_question_streams_its_steps_then_shows_the_verified_answer`,
  `test_a_not_found_answer_is_shown_as_not_found`, `test_a_deleted_document_citation_is_marked`)
  are updated to the badge text. They still check the same facts.
- [ ] **Tests:**
  - `test_answer_card_has_kind_confidence_and_source_chips`;
  - `test_a_deleted_source_chip_says_document_deleted`;
  - `test_injected_text_in_a_source_is_escaped` (end to end through AppTest).
- [ ] RED, then implement, then GREEN; then the full UI suite.

### Task 6: Verify, review, commit
- [ ] Full suite, ruff and `check_spec.py`.
- [ ] **Owner's look check (0 requests):** run `scripts/run_app.sh`. Send screenshots of the
  Documents tab and the Chat tab (the stored E-47 answer) to compare with mockup B. Small visual
  tweaks are done test first.
- [ ] One fresh reviewer (superpowers:requesting-code-review, opus, read-only) on the branch
  diff with this Review Focus. Critical and Important findings are fixed test first; Minor
  findings are ledgered.
- [ ] The staged list, the owner's yes, the commit, the owner's approval, then the `--no-ff`
  merge into `main`. Phase 7 then continues on its branch.

## Verification
- `HF_HUB_OFFLINE=1 uv run pytest -q`, `ruff check` and `ruff format --check`, `check_spec.py`.
- `scripts/run_app.sh` with no key, checking:
  - the badges, header, stats cards and document icons;
  - the answer card on the stored E-47 conversation;
  - focus outlines when tabbing with the keyboard;
  - nothing requested from the internet (the stylesheet test, plus the browser's network tab if
    the owner wants to check).
