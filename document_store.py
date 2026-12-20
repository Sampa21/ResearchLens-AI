"""Local single-user store. One atomic row per uploaded document."""
from contextlib import contextmanager, closing
from pathlib import Path
from hashlib import sha256
from io import BytesIO
import json
import os
import re
import sqlite3
import uuid

import numpy as np
from pypdf import PdfReader
from document_processor import process, Chunk
from retrieval import build, from_vectors

VERSION = "minilm-l6-v2:384:480:80:v3"


@contextmanager
def connect():
    root = Path(os.getenv("RESEARCHLENS_HOME") or Path(__file__).parent / ".local_library")
    root.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(root / "library.sqlite3", timeout=10)) as db, db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA secure_delete=ON")
        db.execute("""CREATE TABLE IF NOT EXISTS documents(
            id TEXT PRIMARY KEY, name TEXT UNIQUE COLLATE NOCASE, title TEXT,
            created TEXT DEFAULT CURRENT_TIMESTAMP, pages INTEGER, size INTEGER,
            digest TEXT UNIQUE, original BLOB, version TEXT, chunks TEXT,
            vectors BLOB, checksum TEXT)""")
        db.execute("""CREATE TABLE IF NOT EXISTS evaluations(
            id TEXT PRIMARY KEY, document TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
            result TEXT NOT NULL, rating TEXT DEFAULT 'Unrated')""")
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("""CREATE TABLE IF NOT EXISTS workspace(
            id TEXT PRIMARY KEY,result TEXT NOT NULL,rating TEXT DEFAULT 'Unrated',visible INTEGER DEFAULT 1)""")
        db.execute("""CREATE TABLE IF NOT EXISTS workspace_sources(
            run TEXT REFERENCES workspace(id) ON DELETE CASCADE,
            document TEXT REFERENCES documents(id),PRIMARY KEY(run,document))""")
        yield db


def catalog():
    with connect() as db:
        return [dict(r) for r in db.execute(
            "SELECT id,name,title,created,pages,size FROM documents ORDER BY rowid")]


def original(uid):
    with connect() as db:
        row = db.execute("SELECT original,digest FROM documents WHERE id=?", (uid,)).fetchone()
        if not row or sha256(row["original"]).hexdigest()!=row["digest"]:
            raise ValueError("Original unavailable or damaged. Restore from a backup.")
        return row["original"]


def cache(pair):
    chunks,index = pair
    text = json.dumps([vars(c) for c in chunks])
    raw = index.reconstruct_n(0,index.ntotal).astype("<f4").tobytes()
    return VERSION,text,raw,sha256(text.encode()+raw).hexdigest()


def save(name,data,encoder):
    if re.search(r'[<>:"/\\|?*\x00-\x1f]',name) or len(name)>240:
        raise ValueError("Choose a simple filename without path characters.")
    digest = sha256(data).hexdigest()
    with connect() as db:
        row = db.execute("SELECT name FROM documents WHERE digest=? OR name=?", (digest,name)).fetchone()
        if row:
            raise ValueError(f"Already stored content or filename: {row['name']}. Select it or rename a different file.")
    chunks = process(name,data)
    title,pages = Path(name).stem,None
    if name.lower().endswith(".pdf"):
        pdf = PdfReader(BytesIO(data))
        pages = len(pdf.pages)
        if pdf.metadata and pdf.metadata.title:
            title = str(pdf.metadata.title).strip()[:240] or title
    pair = build(encoder(),chunks)
    uid = uuid.uuid4().hex
    with connect() as db:
        db.execute("""INSERT INTO documents
            (id,name,title,pages,size,digest,original,version,chunks,vectors,checksum)
            VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            (uid,name,title,pages,len(data),digest,data,*cache(pair)))
    return uid,pair


def restore(uid,encoder):
    with connect() as db:
        r = db.execute("SELECT name,version,chunks,vectors,checksum FROM documents WHERE id=?", (uid,)).fetchone()
    if not r:
        raise ValueError("Document removed. Refresh the library.")
    try:
        text,raw = r["chunks"],r["vectors"]
        if r["version"]!=VERSION or sha256(text.encode()+raw).hexdigest()!=r["checksum"]:
            raise ValueError
        chunks = [Chunk(**item) for item in json.loads(text)]
        if not chunks or any(c.source!=r["name"] or not c.text for c in chunks):
            raise ValueError
        matrix = np.frombuffer(raw,dtype="<f4").reshape(len(chunks),384)
        if not np.isfinite(matrix).all():
            raise ValueError
        return from_vectors(chunks,matrix)
    except (ValueError,TypeError,AttributeError):
        chunks = process(r["name"],original(uid))
        pair = build(encoder(),chunks)
        with connect() as db:
            db.execute("UPDATE documents SET version=?,chunks=?,vectors=?,checksum=? WHERE id=?",(*cache(pair),uid))
        return pair


def delete(uid):
    with connect() as db:
        db.execute("DELETE FROM workspace WHERE id IN (SELECT run FROM workspace_sources WHERE document=?)",(uid,))
        db.execute("DELETE FROM documents WHERE id=?", (uid,))
