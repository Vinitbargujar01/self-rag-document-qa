"""Build the synthetic benchmark corpus (all facts are invented; see eval/corpus/facts.json).

Five documents of different kinds:
  velmora_annual_report_2025.pdf  - 6-page PDF report with a table of contents (headings)
  halcyon7_user_manual.docx       - 5-page Word manual, pages separated by explicit page breaks
  lake_orvane_field_notes.md      - Markdown notes with headings (cited by section/lines, D-019)
  px114_maintenance_log.txt       - plain-text log (cited by section/lines, D-019)
  northbridge_transit_handbook.pdf - 40-page PDF with a table and an image-only page

The corpus contains two deliberate conflicts (warranty length, PX-114 capacity) so the
"sources conflict -> say so and cite both" behavior can be tested.

Usage:  uv run python scripts/build_corpus.py [--out eval/corpus]
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import docx
import pymupdf
from build_handbook import build_handbook

REPORT_TITLE = "Velmora Dynamics Annual Report 2025"
REPORT_PAGES: list[tuple[str, list[str]]] = [
    (
        "Letter from the CEO",
        [
            "Velmora Dynamics was founded in 2009 in Port Senna and designs compact water "
            "purification equipment for homes, clinics and field teams.",
            "Idris Calloway has served as Chief Executive Officer since 2021. In this letter "
            "he thanks the 312 employees who carried the company through a year of expansion.",
            "Our mission remains unchanged: clean water that any household can maintain "
            "without a technician. In 2025 we opened a second plant, extended our flagship "
            "warranty and began work on a new sensor product.",
            "We also faced setbacks. A rejected membrane batch and a long power outage at "
            "our main plant reminded us that resilience must be designed in, not added later.",
        ],
    ),
    (
        "Financial Highlights",
        [
            "Revenue for 2025 reached 48.2 million credits, an increase of 14 percent from "
            "42.3 million credits in 2024.",
            "Operating margin improved to 11.6 percent, compared with 9.8 percent a year "
            "earlier, mainly because of higher plant utilisation.",
            "Research and development spending was 6.1 million credits, or 12.7 percent of "
            "revenue.",
            "Net income for the year was 3.9 million credits. The board proposes no dividend "
            "for 2025 so that cash can fund the second plant ramp-up.",
        ],
    ),
    (
        "Operations",
        [
            "Velmora operates two plants. As of 30 June 2025, Plant PX-114 in Port Senna had a "
            "rated capacity of 220,000 units per year. It produces every Halcyon-7 purifier.",
            "Plant PX-209 in Dunmore Flats opened in March 2025 with a rated capacity of "
            "90,000 units per year. It currently assembles the Halcyon-Mini.",
            "Total headcount was 312 employees on 31 December 2025, up from 268 a year earlier.",
            "Average order lead time fell from 19 days to 11 days after the second plant "
            "came online.",
        ],
    ),
    (
        "Products",
        [
            "The Halcyon-7 purifier is our flagship product and accounted for 61 percent of "
            "2025 revenue.",
            "The Halcyon-Mini, a countertop unit for small households, accounted for 27 "
            "percent of revenue. Spare filters and service made up the remaining 12 percent.",
            "The warranty on the Halcyon-7 was extended to 5 years for units sold after "
            "1 July 2025.",
            "The Tessel sensor kit, which reports water quality to a phone, is planned for "
            "launch in the third quarter of 2026.",
        ],
    ),
    (
        "Sustainability",
        [
            "In 2025 we recycled 78 percent of process water across both plants. Our target "
            "is 90 percent by 2028.",
            "Scope 2 emissions were 1,840 tonnes of CO2 equivalent, down 6 percent from the "
            "previous year.",
            "All Halcyon-7 packaging has been plastic-free since January 2025.",
        ],
    ),
    (
        "Risks and Outlook",
        [
            "Corvel Membranes supplies about 70 percent of our filtration membranes. A "
            "disruption at this supplier is our largest operational risk.",
            "To reduce this dependency, a second membrane supplier will be qualified during 2026.",
            "For 2026 the company expects revenue between 52 and 55 million credits.",
        ],
    ),
]

MANUAL_TITLE = "Halcyon-7 Purifier User Manual"
MANUAL_PAGES: list[tuple[str, list[str]]] = [
    (
        "Introduction and Safety",
        [
            "This manual covers the Halcyon-7 purifier, edition 3.2.",
            "Do not operate the purifier with inlet water warmer than 41 degrees Celsius.",
            "The minimum inlet pressure is 1.5 bar. Below this pressure the unit stops "
            "filtering and shows an error code.",
            "Keep the unit away from direct sunlight and from freezing temperatures.",
        ],
    ),
    (
        "Installation",
        [
            "The Halcyon-7 requires a 230 V power supply and a cold water inlet.",
            "Leave at least 15 cm of free space around the unit for ventilation and filter access.",
            "After installation, run the flush programme for 10 minutes and discard the "
            "water before first use.",
        ],
    ),
    (
        "Maintenance",
        [
            "Replace the sediment filter every 90 days.",
            "Replace the membrane every 24 months, or earlier if error E-52 appears.",
            "The cleaning cycle CLN-3 runs for 18 minutes and should be started once a month.",
            "A blinking amber status light means a filter replacement is due.",
        ],
    ),
    (
        "Troubleshooting",
        [
            "Error E-47 means the inlet pressure is too low. Check that the supply valve is "
            "fully open.",
            "Error E-52 means the membrane is fouled. Run cleaning cycle CLN-3; if the error "
            "returns, replace the membrane.",
            "Error E-60 means a water quality sensor has failed. Contact service; do not "
            "drink the water until the unit is repaired.",
        ],
    ),
    (
        "Warranty and Service",
        [
            "The Halcyon-7 is covered by a warranty of 3 years from the date of purchase.",
            "Register the product within 30 days of purchase to activate the warranty.",
            "The service hotline is open from 08:00 to 18:00, Monday to Friday.",
        ],
    ),
]

FIELD_NOTES_MD = """# Lake Orvane Survey Field Notes

Field team: Asha Pemberton (lead), Tomas Rehn, Lia Okafor.

## Site overview

Lake Orvane covers an area of 12.4 square kilometres and has a maximum depth of 38 metres.
The survey ran over two days in September 2025 from a camp on the eastern shore.

## Day 1

Surface water temperature was 14.2 degrees Celsius at 09:00.
Dissolved oxygen at the surface measured 8.9 mg/L.
Wind from the west made sampling on the open water slow in the afternoon.

## Day 2

Turbidity averaged 3.1 NTU across the open-water sites.
The boat motor failed at noon on day 2, so site S4 was reached by rowing.
Camp drinking water was produced with two Halcyon-7 units, which ran without errors.

## Sampling sites

Four sites were sampled: S1, S2, S3 and S4.
Site S3, near the northern inlet, had the highest nitrate level at 4.8 mg/L.
Site S1 had the lowest nitrate level at 0.9 mg/L.

## Open issues

The boat motor needs a new fuel pump before the next survey.
The next survey is planned for April 2026.
"""

MAINTENANCE_LOG_TXT = """PLANT PX-114 MAINTENANCE LOG 2025

2025-01-14  Line 2 stopped for 3 hours. Conveyor belt replaced. Technician: R. Osei.
2025-02-03  Pressure sensors on Line 1 recalibrated after drift of 0.2 bar.
2025-03-22  Two technicians sent to Plant PX-209 to support commissioning.
2025-05-09  Membrane batch MB-5521 from Corvel Membranes rejected: defect rate 4 percent, limit is 2 percent.
2025-06-30  Annual safety audit passed with 2 minor findings.
2025-08-17  Power outage lasted 5 hours 40 minutes. Backup generator G-2 failed to start.
2025-09-02  Generator G-2 repaired: faulty fuel valve replaced.
2025-10-11  Shift output record: 1,212 units in one shift.
2025-11-20  Plant headcount: 184 staff.
2025-12-15  Line 3 commissioned. Plant PX-114 capacity upgraded to 240,000 units per year.
"""


def build_pdf(path: Path) -> None:
    doc = pymupdf.open()
    toc: list[list[object]] = []
    for number, (heading, paragraphs) in enumerate(REPORT_PAGES, start=1):
        page = doc.new_page(width=595, height=842)
        if number == 1:
            page.insert_text((56, 70), REPORT_TITLE, fontsize=20, fontname="hebo")
        page.insert_text((56, 110), heading, fontsize=15, fontname="hebo")
        body = "\n\n".join(paragraphs)
        rest = page.insert_textbox(
            pymupdf.Rect(56, 130, 539, 786), body, fontsize=11, fontname="helv"
        )
        if rest < 0:
            raise RuntimeError(f"text overflow on report page {number}")
        page.insert_text((290, 815), str(number), fontsize=9, fontname="helv")
        toc.append([1, heading, number])
    doc.set_toc(toc)
    doc.set_metadata({"title": REPORT_TITLE, "author": "Velmora Dynamics"})
    doc.save(path, garbage=4, deflate=True)
    doc.close()


def build_docx(path: Path) -> None:
    document = docx.Document()
    document.core_properties.title = MANUAL_TITLE
    document.add_heading(MANUAL_TITLE, level=0)
    for number, (heading, paragraphs) in enumerate(MANUAL_PAGES, start=1):
        if number > 1:
            document.add_page_break()
        document.add_heading(heading, level=1)
        for text in paragraphs:
            document.add_paragraph(text)
    document.save(str(path))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("eval/corpus"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    build_pdf(args.out / "velmora_annual_report_2025.pdf")
    build_docx(args.out / "halcyon7_user_manual.docx")
    build_handbook(args.out / "northbridge_transit_handbook.pdf")
    (args.out / "lake_orvane_field_notes.md").write_text(FIELD_NOTES_MD, encoding="utf-8")
    (args.out / "px114_maintenance_log.txt").write_text(MAINTENANCE_LOG_TXT, encoding="utf-8")
    write_manifest(args.out)
    print(f"corpus written to {args.out} (PDF/DOCX bytes differ on every build; re-ingest)")


def write_manifest(folder: Path) -> None:
    """Record sha256 of every corpus document; tests fail if a file changes afterwards."""
    lines = [
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}"
        for p in sorted(folder.iterdir())
        if p.suffix in {".pdf", ".docx", ".md", ".txt"}
    ]
    (folder / "MANIFEST.sha256").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
