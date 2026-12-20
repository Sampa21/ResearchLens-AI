import re
import unicodedata
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from pypdf import PdfReader


@dataclass(frozen=True)
class Chunk:
    source: str
    page: int | None
    id: str
    text: str
    section: str = ""


def page_text(page):
    """Ignore explicit space glyphs overprinted by the next glyph on the same baseline."""
    from copy import copy
    from pypdf.generic import NameObject
    stream = page.get_contents()
    if stream is None:
        return ""
    ops = stream.operations
    if not isinstance(ops,list):
        return page.extract_text()
    remove = set()
    for i,(args,op) in enumerate(ops):
        if op!=b"Tj" or args!=[" "]:
            continue
        before=i-1
        while before>=0 and ops[before][1] in (b"Tc",b"Tw"):
            before-=1
        if before<0 or ops[before][1]!=b"Tm":
            continue
        pos = ops[before][0]
        j = i+1
        while j<len(ops) and ops[j][1] in (b"Tf",b"Tc",b"Tw"):
            j+=1
        if j+1>=len(ops) or ops[j][1]!=b"Tm":
            continue
        nxt = ops[j][0]
        if (len(pos)==len(nxt)==6 and pos[1]==pos[2]==nxt[1]==nxt[2]==0
                and abs(pos[4]-nxt[4])<0.25 and abs(pos[5]-nxt[5])<0.08):
            remove.add(i)
    if not remove:
        return page.extract_text()
    clone = copy(page)
    stream.operations = [item for i,item in enumerate(ops) if i not in remove]
    from pypdf.generic import DecodedStreamObject
    rebuilt = DecodedStreamObject()
    rebuilt.set_data(stream.get_data())
    clone[NameObject("/Contents")] = rebuilt
    original = page.extract_text()
    candidate = clone.extract_text()
    return candidate if candidate.replace(" ","")==original.replace(" ","") else original


def sections(raw, current):
    # Expand typographic ligatures without converting scientific exponents or subscripts.
    raw = unicodedata.normalize("NFC", raw.replace("\x00", " "))
    raw = raw.translate(str.maketrans({ch:unicodedata.normalize("NFKC",ch) for ch in "ﬀﬁﬂﬃﬄﬅﬆ"}))
    raw = re.sub(r"(?<=[A-Z])-\s+(?=[A-Z]{2,}\b)", "-", raw)
    raw = re.sub(r"(?<=[a-z])-\s*\n\s*(?=[a-z])", "", raw)
    lines = []
    for line in raw.splitlines():
        line = line.strip()
        line = re.sub(r"^(?:[IVX]+\.\s+)(?=[A-Z]{3})","",line)
        heading = re.fullmatch(r"(?i:abstract|introduction|background|references|conclusions?|methods?|materials and methods|methodology|results(?: and discussion)?|limitations|discussion|experiments|future work|related work|acknowledg(?:e)?ments)|\d+(?:\.\d+)*\.?\s+[A-Z].{1,67}", line)
        if heading and not line.endswith(".") and not re.search(r"\bet al\.",line):
            if lines:
                yield current, " ".join(lines)
            current, lines = line, []
        if line:
            lines.append(" ".join(line.split()))
    yield current, " ".join(lines)


def windows(text, size, overlap):
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            stops = [m.end() for m in re.finditer(r'[.!?](?=\s+[A-Z0-9])', text[start:end])]
            if stops and stops[-1] > max(overlap, size // 2):
                end = start + stops[-1]
            elif (space := text.rfind(" ", start + overlap + 1, end)) > start:
                end = space
        yield text[start:end].strip()
        if end == len(text):
            break
        new = end - overlap
        # Keep complete sentences in the overlap when possible.
        stops = list(re.finditer(r"[.!?]\s+", text[new:end+1]))
        if stops:
            new += stops[0].end()
        elif (space := text.find(" ", new, end+1)) >= 0:
            new = space + 1
        start = max(start + 1, new)


def process(name, data, size=480, overlap=80):
    if not 0 <= overlap < size:
        raise ValueError("Invalid chunk overlap")
    suffix = Path(name).suffix.lower()
    if suffix == ".pdf":
        try:
            pages = [(i, page_text(p)) for i, p in enumerate(PdfReader(BytesIO(data)).pages, 1)]
        except Exception as exc:
            raise ValueError("Unreadable, encrypted or damaged PDF") from exc
    elif suffix == ".txt":
        pages = [(None, data.decode("utf-8-sig"))]
    else:
        raise ValueError("Select PDF or UTF-8 TXT")
    chunks, section = [], ""
    for page, raw in pages:
        for section, text in sections(raw, section):
            for passage in windows(text, size, overlap):
                if passage:
                    chunks.append(Chunk(name, page, f"C{len(chunks)+1}", passage, section))
    if not chunks:
        raise ValueError("No extractable text. Scanned PDFs need OCR first.")
    return chunks
