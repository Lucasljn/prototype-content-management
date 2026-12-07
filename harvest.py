"""Part 1 - Harvest arXiv metadata with OAI-PMH, clean it and store it in SQLite.

    python harvest.py                 # cs.DL + cs.IR since 2024-01-01
    python harvest.py --from 2025-01-01 --max-pages 2
"""
import argparse
import re
import time
import xml.etree.ElementTree as ET

import requests

import db
from config import (MIN_ABSTRACT_WORDS, OAI_DELAY_S, OAI_FROM, OAI_SETS,
                    OAI_URL, TARGET_SIZE)

NS = {
    "oai": "http://www.openarchives.org/OAI/2.0/",
    "arxiv": "http://arxiv.org/OAI/arXiv/",
}


# --------------------------------------------------------------------------- #
# 1. Harvesting
# --------------------------------------------------------------------------- #
def fetch(params, session, retries=5):
    """GET one OAI-PMH page, honouring arXiv's 503 + Retry-After."""
    for _ in range(retries):
        r = session.get(OAI_URL, params=params, timeout=120)
        if r.status_code == 503:
            wait = int(r.headers.get("Retry-After", 10))
            print(f"  server busy, waiting {wait}s")
            time.sleep(wait)
            continue
        r.raise_for_status()
        return r.text
    raise RuntimeError("OAI-PMH server kept answering 503")


def harvest_set(set_spec, date_from, session, max_pages=None):
    """Yield raw <record> elements, following resumptionTokens page by page."""
    params = {"verb": "ListRecords", "metadataPrefix": "arXiv",
              "set": set_spec, "from": date_from}
    page = 0
    while True:
        page += 1
        root = ET.fromstring(fetch(params, session))
        err = root.find("oai:error", NS)
        if err is not None:
            if err.get("code") == "noRecordsMatch":
                return
            raise RuntimeError(f"OAI error: {err.get('code')} {err.text}")
        records = root.findall(".//oai:record", NS)
        print(f"  {set_spec} page {page}: {len(records)} records")
        yield from records
        token = root.find(".//oai:resumptionToken", NS)
        if token is None or not (token.text or "").strip():
            return
        if max_pages and page >= max_pages:
            return
        params = {"verb": "ListRecords", "resumptionToken": token.text.strip()}
        time.sleep(OAI_DELAY_S)


def parse_record(rec):
    """Turn one OAI <record> into a raw dict (None for deleted records)."""
    header = rec.find("oai:header", NS)
    if header is not None and header.get("status") == "deleted":
        return None
    meta = rec.find(".//arxiv:arXiv", NS)
    if meta is None:
        return None

    def text(tag):
        el = meta.find(f"arxiv:{tag}", NS)
        return (el.text or "").strip() if el is not None and el.text else ""

    authors = []
    for a in meta.findall("arxiv:authors/arxiv:author", NS):
        key = a.find("arxiv:keyname", NS)
        fore = a.find("arxiv:forenames", NS)
        authors.append(((key.text if key is not None else "") or "",
                        (fore.text if fore is not None else "") or ""))
    return {
        "id": text("id"),
        "title": text("title"),
        "abstract": text("abstract"),
        "authors": authors,
        "date": text("updated") or text("created"),
        "categories": text("categories"),
        "doi": text("doi") or None,
    }


# --------------------------------------------------------------------------- #
# 2. Cleaning (metadata quality)
# --------------------------------------------------------------------------- #
LATEX_MATH = re.compile(r"\$\$.*?\$\$|\$[^$]*\$", re.S)
LATEX_CMD_ARG = re.compile(r"\\(?:emph|textit|textbf|texttt|mathrm|mathbf|url|href)\s*\{([^{}]*)\}")
LATEX_CMD = re.compile(r"\\[a-zA-Z]+\*?")
VERSION = re.compile(r"v\d+$")


LATEX_DROP = re.compile(r"\\(?:cite[a-z]*|ref|label|footnote)\s*\{[^{}]*\}")


def clean_text(s):
    s = LATEX_MATH.sub(" ", s)
    s = LATEX_DROP.sub(" ", s)
    s = LATEX_CMD_ARG.sub(r"\1", s)
    s = LATEX_CMD.sub(" ", s)
    s = s.replace("{", "").replace("}", "").replace("~", " ")
    return re.sub(r"\s+", " ", s).strip()


def format_authors(authors):
    """[('Smith', 'John A.')] -> 'Smith, J. A.'  (one unified format)"""
    out = []
    for key, fore in authors:
        key = clean_text(key)
        initials = " ".join(f"{p[0]}." for p in re.split(r"[\s\-]+", clean_text(fore)) if p)
        out.append(f"{key}, {initials}" if initials else key)
    return "; ".join(a for a in out if a)


def clean(records, min_words=MIN_ABSTRACT_WORDS):
    """Normalise, deduplicate (latest version per ID), drop short abstracts."""
    stats = {"harvested": len(records), "duplicates": 0, "too_short": 0}
    by_id = {}
    for r in records:
        pid = VERSION.sub("", r["id"])
        paper = {
            "id": pid,
            "title": clean_text(r["title"]),
            "abstract": clean_text(r["abstract"]),
            "authors": format_authors(r["authors"]) if isinstance(r["authors"], list) else r["authors"],
            "date": r["date"],
            "categories": r["categories"],
            "doi": r.get("doi"),
        }
        if pid in by_id:
            stats["duplicates"] += 1
            if (paper["date"] or "") <= (by_id[pid]["date"] or ""):
                continue
        by_id[pid] = paper
    papers = []
    for p in by_id.values():
        if len(p["abstract"].split()) < min_words or not p["title"]:
            stats["too_short"] += 1
            continue
        papers.append(p)
    return papers, stats


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="date_from", default=OAI_FROM)
    ap.add_argument("--sets", nargs="+", default=OAI_SETS)
    ap.add_argument("--max-pages", type=int, default=None, help="per set (for quick tests)")
    ap.add_argument("--limit", type=int, default=TARGET_SIZE, help="keep the N most recent clean papers (0 = all)")
    args = ap.parse_args()

    session = requests.Session()
    session.headers["User-Agent"] = "BeyondKeywords-BIT-course-project/1.0"
    raw = []
    for s in args.sets:
        print(f"Harvesting {s} from {args.date_from}")
        for rec in harvest_set(s, args.date_from, session, args.max_pages):
            p = parse_record(rec)
            if p:
                raw.append(p)
        time.sleep(OAI_DELAY_S)

    papers, stats = clean(raw)
    if args.limit and len(papers) > args.limit:
        papers = sorted(papers, key=lambda p: p["date"] or "", reverse=True)[: args.limit]
    con = db.connect()
    db.upsert(con, papers)
    total = con.execute("SELECT COUNT(*) FROM papers").fetchone()[0]
    print(f"\n{stats['harvested']} records harvested, -{stats['duplicates']} duplicates, "
          f"-{stats['too_short']} empty/short abstracts -> {len(papers)} clean papers "
          f"(database now holds {total})")


if __name__ == "__main__":
    main()
