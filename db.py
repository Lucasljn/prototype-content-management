"""SQLite storage: the single source of truth for paper metadata."""
import sqlite3

from config import DB_PATH, DATA_DIR

SCHEMA = """
CREATE TABLE IF NOT EXISTS papers (
    id          TEXT PRIMARY KEY,   -- arXiv ID without version
    title       TEXT NOT NULL,
    abstract    TEXT NOT NULL,
    authors     TEXT NOT NULL,      -- "Smith, J.; Li, W."
    date        TEXT,               -- YYYY-MM-DD (latest version)
    categories  TEXT,               -- space separated
    doi         TEXT
);
"""

FIELDS = ["id", "title", "abstract", "authors", "date", "categories", "doi"]


def connect(path=DB_PATH):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    return con


def upsert(con, papers):
    con.executemany(
        f"INSERT OR REPLACE INTO papers ({','.join(FIELDS)}) "
        f"VALUES ({','.join('?' * len(FIELDS))})",
        [tuple(p.get(f) for f in FIELDS) for p in papers],
    )
    con.commit()


def all_papers(con):
    return [dict(r) for r in con.execute("SELECT * FROM papers ORDER BY id")]


def get_many(con, ids):
    """Return papers in the order of `ids`."""
    if not ids:
        return []
    rows = con.execute(
        f"SELECT * FROM papers WHERE id IN ({','.join('?' * len(ids))})", list(ids)
    ).fetchall()
    by_id = {r["id"]: dict(r) for r in rows}
    return [by_id[i] for i in ids if i in by_id]
