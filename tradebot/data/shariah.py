"""Import the Securities Commission (SC) list of Shariah-compliant securities from its PDF."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from ..config import UNIVERSE_DIR

ROW = re.compile(r"(?<!\d)\d{1,3}\.\s+(\d{4,5})(?!\d)")
START = re.compile(r"LIST OF SHARIAH-\s*COMPLIANT SECURITIES\s+–\s+(\w+ \d{4})")


def parse_text(text: str) -> tuple[list[str], list[str], str]:
    """Return (stock codes, business-trust codes, edition). Tables 1-2, before the main list, are ignored."""
    starts = list(START.finditer(text))
    if not starts:
        raise ValueError("this does not look like the SC Shariah list")
    body = text[starts[0].end():]
    main, _, trusts = body.partition("Islamic business trust")  # listed apart, not in the SC total
    return list(dict.fromkeys(ROW.findall(main))), ROW.findall(trusts), starts[0].group(1)


def official_total(text: str) -> int | None:
    """The compliant-securities total the SC prints in Table 3."""
    m = re.search(r"Total\s+(?:Jumlah\s+)?(\d[\d,]*)\s+[\d,]+\s+\d+%", text)
    return int(m.group(1).replace(",", "")) if m else None


def import_pdf(path: str | Path) -> dict:
    from pypdf import PdfReader

    text = "\n".join(p.extract_text() for p in PdfReader(str(path)).pages)
    codes, trusts, edition = parse_text(text)
    total = official_total(text)
    if total is None or len(codes) != total:
        raise ValueError(f"read {len(codes)} codes but the SC total is {total}; list not saved")
    pd.DataFrame({"symbol": [f"{c}.KL" for c in codes + trusts], "shariah": "yes", "source": f"SC list {edition}"}
                 ).to_csv(UNIVERSE_DIR / "shariah_bursa.csv", index=False)
    return {"count": len(codes), "edition": edition}
