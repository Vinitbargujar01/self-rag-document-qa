"""Synthetic 40-page PDF: Northbridge Regional Transit Operations Handbook 2025.

All facts are invented (recorded in eval/corpus/facts.json). It stresses the pipeline with
long sections that span several pages, a ruled table (page 4), and one image-only page with
no text layer (page 39), which the parse report must flag.
Filler paragraphs are generic procedure text, seeded so the file is reproducible.
"""

from __future__ import annotations

import random
from pathlib import Path

import pymupdf

TITLE = "Northbridge Regional Transit Operations Handbook 2025"
PAGE_W, PAGE_H = 595, 842
SCANNED_PAGE = 39
TABLE_PAGE = 4

# (title, first page, last page); a section's heading is printed on its first page only.
SECTIONS: list[tuple[str, int, int]] = [
    ("Introduction", 1, 2),
    ("Network and Routes", 3, 6),
    ("Fares and Tickets", 7, 9),
    ("Vehicle Fleet", 10, 13),
    ("Depots", 14, 16),
    ("Driver Shifts and Breaks", 17, 20),
    ("Incident Reporting", 21, 24),
    ("Accessibility", 25, 27),
    ("Winter Operations", 28, 31),
    ("Vehicle Maintenance", 32, 35),
    ("Performance in 2025", 36, 38),
    ("Appendix A: Emergency Contacts", 39, 39),
    ("Appendix B: Abbreviations", 40, 40),
]

FACT_SENTENCES: dict[int, list[str]] = {
    1: [
        "Northbridge Regional Transit operates 14 bus routes and 2 tram lines across the "
        "Northbridge region."
    ],
    2: ["The operations control room is staffed 24 hours a day at 40 Calder Street."],
    3: ["The table on the next page lists the main routes with their length and stops."],
    7: ["A single adult fare costs 2.80 credits and includes free transfers for 60 minutes."],
    8: ["A day pass costs 7.50 credits and is valid until 04:00 the following morning."],
    9: ["Riders aged 65 and over travel free outside the morning peak."],
    10: ["The bus fleet has 186 vehicles, of which 64 are battery-electric."],
    12: ["The tram fleet consists of 22 low-floor trams."],
    14: ["Kestrel Depot can store 90 buses overnight."],
    17: ["A driver shift may not exceed 9 hours 30 minutes, including breaks."],
    18: ["Drivers must take a break of at least 30 minutes after 4 hours 30 minutes of driving."],
    21: ["Every incident must be reported to the control room within 15 minutes."],
    22: ["Incident reports are written on form IR-9 and submitted before the end of the shift."],
    25: ["Every bus ramp is tested at the start of each shift."],
    29: ["When snow depth exceeds 10 cm, Route 7 is diverted via Harlow Road."],
    32: ["Brake inspections are carried out every 20,000 km."],
    36: ["On-time performance in 2025 was 91.3 percent."],
    37: ["Ridership in 2025 reached 38.6 million boardings."],
    40: [
        "IR-9: the incident report form. OCC: operations control centre. "
        "LF: low-floor vehicle. BEV: battery-electric vehicle."
    ],
}

TABLE_HEADER = ["Route", "Terminals", "Length (km)", "Stops", "Weekday frequency (min)"]
TABLE_ROWS = [
    ["1", "Central - Harbour", "12.4", "31", "8"],
    ["3", "Central - Westfield", "18.9", "44", "12"],
    ["7", "Airport - Central", "24.6", "22", "15"],
    ["12", "Northgate - Riverside", "9.7", "26", "10"],
    ["T1", "Central - University", "7.2", "15", "6"],
    ["T2", "Harbour - Eastpoint", "8.8", "18", "7"],
]

SCANNED_LINES = [
    "Appendix A: Emergency Contacts",
    "",
    "Emergency duty manager: Priya Nandakumar, extension 7710.",
    "Control room supervisor on call: see the weekly rota.",
    "Depot security: contact the control room first.",
]

FILLER = [
    "Supervisors review this procedure with new staff during their first week.",
    "Any deviation from the procedure should be recorded in the shift log.",
    "Where local instructions differ, the control room decides which instruction applies.",
    "Staff should keep the relevant checklist within reach while carrying out the task.",
    "Questions about this section can be raised at the team briefing.",
    "The procedure applies on all days of the week unless a notice states otherwise.",
    "Teams are encouraged to suggest improvements through their line manager.",
    "Records must be legible and signed by the person who carried out the work.",
    "Safety always takes priority over keeping to the timetable.",
    "Changes to this section are announced on the staff notice board before they apply.",
    "Equipment that appears damaged must not be used until it has been checked.",
    "Each team keeps a printed copy of this handbook at its main workstation.",
    "Supervisors confirm that the steps have been followed before signing off a shift.",
    "Clear communication with colleagues reduces the risk of mistakes.",
    "If a step cannot be completed, staff inform the control room and wait for instructions.",
    "Customer questions should be answered politely and passed on where needed.",
    "Training records show which staff are qualified for each task.",
    "Staff wear the issued high-visibility clothing whenever they work near moving vehicles.",
    "Handover notes describe anything the next shift needs to know.",
    "Local managers may add site instructions as long as they do not conflict with this text.",
    "Keeping work areas tidy makes inspections quicker and safer.",
    "Staff who are unsure how to proceed should stop and ask before continuing.",
    "Lessons learned from past events are shared so that the same problem is not repeated.",
    "Contractors working on site follow the same rules as employees.",
]


def _filler_paragraphs(rng: random.Random, count: int) -> list[str]:
    paragraphs = []
    for _ in range(count):
        paragraphs.append(" ".join(rng.sample(FILLER, 4)))
    return paragraphs


def _section_for_page(page: int) -> tuple[str, int]:
    for title, first, last in SECTIONS:
        if first <= page <= last:
            return title, first
    raise ValueError(page)


def _draw_table(page: pymupdf.Page, top: float) -> float:
    widths = [50, 170, 80, 50, 133]
    row_h = 22
    x0 = 56
    rows = [TABLE_HEADER, *TABLE_ROWS]
    for r, row in enumerate(rows):
        y = top + r * row_h
        x = x0
        for c, cell in enumerate(row):
            rect = pymupdf.Rect(x, y, x + widths[c], y + row_h)
            page.draw_rect(rect, color=(0, 0, 0), width=0.7)
            font = "hebo" if r == 0 else "helv"
            page.insert_text((x + 4, y + 15), cell, fontsize=9 if r == 0 else 10, fontname=font)
            x += widths[c]
    return top + len(rows) * row_h


def _scanned_pixmap() -> pymupdf.Pixmap:
    tmp = pymupdf.open()
    page = tmp.new_page(width=PAGE_W, height=PAGE_H)
    y = 90
    for i, line in enumerate(SCANNED_LINES):
        page.insert_text((56, y), line, fontsize=15 if i == 0 else 11, fontname="helv")
        y += 24
    pix = page.get_pixmap(dpi=110)
    tmp.close()
    return pix


def build_handbook(path: Path) -> None:
    rng = random.Random(20251125)
    doc = pymupdf.open()
    toc: list[list[object]] = []
    for number in range(1, 41):
        page = doc.new_page(width=PAGE_W, height=PAGE_H)
        title, first = _section_for_page(number)
        if number == SCANNED_PAGE:
            page.insert_image(page.rect, pixmap=_scanned_pixmap())
            toc.append([1, title, number])
            continue
        y = 70
        if number == 1:
            page.insert_text((56, y), TITLE, fontsize=18, fontname="hebo")
            y += 40
        if number == first:
            page.insert_text((56, y), title, fontsize=15, fontname="hebo")
            toc.append([1, title, number])
            y += 20
        if number == TABLE_PAGE:
            page.insert_textbox(
                pymupdf.Rect(56, y, 539, y + 40),
                "Main routes and weekday service levels:",
                fontsize=11,
                fontname="helv",
            )
            y = _draw_table(page, y + 30) + 20
        paragraphs = list(FACT_SENTENCES.get(number, []))
        paragraphs += _filler_paragraphs(rng, 3 if number == TABLE_PAGE else 5)
        if paragraphs and number in FACT_SENTENCES:
            # put the fact after the first filler paragraph so it is not always at the top
            fact = paragraphs.pop(0)
            paragraphs.insert(1, fact)
        rest = page.insert_textbox(
            pymupdf.Rect(56, y, 539, 790),
            "\n\n".join(paragraphs),
            fontsize=10.5,
            fontname="helv",
        )
        if rest < 0:
            raise RuntimeError(f"text overflow on handbook page {number}")
        page.insert_text((290, 815), str(number), fontsize=9, fontname="helv")
    doc.set_toc(toc)
    doc.set_metadata({"title": TITLE, "author": "Northbridge Regional Transit"})
    doc.save(path, garbage=4, deflate=True)
    doc.close()
