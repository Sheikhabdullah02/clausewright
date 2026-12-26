"""Document ingestion, structure-aware chunking and persistent chunk storage.

Supported inputs: TXT (UTF-8), PDF (text layer only, via pypdf) and DOCX
(paragraph text, via python-docx). OCR is NOT supported: a PDF without a text
layer is reported as an error instead of being silently skipped.
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

SUPPORTED_SUFFIXES = (".txt", ".pdf", ".docx")

# "1.1 text", "1.1. text", "1.1) text", "1.2.3 text", "Clause 1.1 text"
CLAUSE_RE = re.compile(r"^(?:clause\s+)?(\d+(?:\.\d+)+)[.)]?\s+(\S.*)$", re.IGNORECASE)
# "1. Heading", "1 Heading", "1) Heading", "Section 1: Heading", "Section 1 - Heading"
SECTION_RE = re.compile(r"^(?:section\s+)?(\d+)[.):]?\s+(?:[-–:]\s*)?(\S.*)$", re.IGNORECASE)
# 2026/27, 2026-27, 2026/2027, 2026 - 2027
YEAR_RE = re.compile(r"\b(20\d{2})\s*[/\-–]\s*(\d{4}|\d{2})\b")
MAX_HEADING_WORDS = 12


class DocumentError(Exception):
    """A document could not be read or contains no usable policy text."""


@dataclass
class Chunk:
    """One numbered policy clause plus the metadata needed to cite it."""

    chunk_id: str
    doc_id: str
    doc_title: str
    year: str
    section_number: str
    section_title: str
    clause: str
    text: str
    source_file: str

    def citation(self) -> str:
        """Human-readable citation, e.g.
        'Assessment and Marking Policy (2026/27), Section 3 – Resits, Clause 3.1'."""
        section = f"Section {self.section_number}"
        if self.section_title:
            section += f" – {self.section_title}"
        return f"{self.doc_title} ({self.year}), {section}, Clause {self.clause}"


@dataclass
class IngestReport:
    """Result of ingesting a folder: chunks plus everything that went wrong."""

    chunks: list[Chunk] = field(default_factory=list)
    documents: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    errors: list[dict] = field(default_factory=list)


# --------------------------------------------------------------------------- reading

def read_document(path: str | Path) -> str:
    """Return the raw text of a TXT, PDF or DOCX file.

    Raises DocumentError (never a library-specific exception) for missing files,
    unsupported formats, corrupted files and files without extractable text.
    """
    path = Path(path)
    if not path.is_file():
        raise DocumentError(f"{path}: file not found")
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise DocumentError(
            f"{path.name}: unsupported file type '{suffix or '(none)'}'; "
            f"supported types are {', '.join(SUPPORTED_SUFFIXES)}")

    if suffix == ".txt":
        try:
            text = path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError as exc:
            raise DocumentError(f"{path.name}: not valid UTF-8 text ({exc})") from exc
    elif suffix == ".pdf":
        text = _read_pdf(path)
    else:
        text = _read_docx(path)

    if not text.strip():
        hint = (" The PDF may be a scanned image; OCR is not supported, so supply a "
                "PDF with a text layer, a DOCX or a TXT version." if suffix == ".pdf" else "")
        raise DocumentError(f"{path.name}: no extractable text.{hint}")
    return text


def _read_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
        from pypdf.errors import PdfReadError
    except ImportError as exc:  # pragma: no cover - dependency documented in requirements.txt
        raise DocumentError("PDF support needs pypdf: pip install -r requirements.txt") from exc
    try:
        reader = PdfReader(str(path))
        if reader.is_encrypted:
            raise DocumentError(f"{path.name}: PDF is encrypted")
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    except DocumentError:
        raise
    except (PdfReadError, ValueError, KeyError, TypeError, OSError) as exc:
        raise DocumentError(f"{path.name}: could not read PDF, file may be corrupted ({exc})") from exc


def _read_docx(path: Path) -> str:
    try:
        from docx import Document
        from docx.opc.exceptions import PackageNotFoundError
    except ImportError as exc:  # pragma: no cover
        raise DocumentError("DOCX support needs python-docx: pip install -r requirements.txt") from exc
    import zipfile
    try:
        return "\n".join(p.text for p in Document(str(path)).paragraphs)
    except (PackageNotFoundError, zipfile.BadZipFile, KeyError, ValueError, OSError) as exc:
        raise DocumentError(f"{path.name}: could not read DOCX, file may be corrupted ({exc})") from exc


# --------------------------------------------------------------------------- metadata

def extract_year(lines: list[str]) -> str:
    """Academic year from the document header (first 5 lines), normalised to
    'YYYY/YY'. Returns 'unknown' when absent or implausible."""
    for line in lines[:5]:
        for m in YEAR_RE.finditer(line):
            start, end = int(m.group(1)), int(m.group(2)[-2:])
            if end == (start + 1) % 100:
                return f"{start}/{end:02d}"
    return "unknown"


def extract_title(lines: list[str], doc_id: str) -> tuple[str, bool]:
    """Document title from the first line, with any trailing '(...)' removed.

    Returns (title, first_line_used). If the first line is already a section or
    clause, the title falls back to the file stem ('assessment_policy' ->
    'Assessment Policy')."""
    if lines and not CLAUSE_RE.match(lines[0]) and not SECTION_RE.match(lines[0]):
        title = re.sub(r"\s*\([^)]*\)\s*$", "", lines[0]).strip()
        if title:
            return title, True
    return doc_id.replace("_", " ").replace("-", " ").title(), False


def _looks_like_heading(number: int, title: str, current: int | None) -> bool:
    """Headings are short, capitalised, not sentence-terminated and numbered
    after the current section. This stops a wrapped line such as
    '5 working days of the deadline' being mistaken for a heading."""
    return (
        title[:1].isupper()
        and len(title.split()) <= MAX_HEADING_WORDS
        and not title.rstrip().endswith((".", ",", ";"))
        and (current is None or number > current)
    )


# --------------------------------------------------------------------------- chunking

def chunk_document(text: str, doc_id: str, source_file: str = "",
                   warnings: list[str] | None = None) -> list[Chunk]:
    """Split policy text into one chunk per numbered clause.

    Wrapped lines are joined to the clause they continue. A clause is always
    associated with the section given by the first part of its own number, so
    a missing heading cannot attach it to the previous section. Lines that
    belong to no clause (preamble, section introductions) are reported in
    `warnings` instead of being dropped silently.
    """
    warnings = warnings if warnings is not None else []
    lines = [" ".join(ln.split()) for ln in text.splitlines()]
    lines = [ln for ln in lines if ln]
    year = extract_year(lines)
    title, title_used = extract_title(lines, doc_id)
    if year == "unknown":
        warnings.append(f"{doc_id}: no academic year found in the document header")

    chunks: list[Chunk] = []
    sections: dict[str, str] = {}
    current_section: int | None = None
    current: Chunk | None = None
    seen_ids: dict[str, int] = {}

    for idx, line in enumerate(lines):
        if idx == 0 and title_used:
            continue
        clause_m = CLAUSE_RE.match(line)
        section_m = None if clause_m else SECTION_RE.match(line)
        if clause_m:
            number, body = clause_m.groups()
            sec_no = number.split(".")[0]
            if sec_no not in sections:
                warnings.append(f"{doc_id}: clause {number} has no section heading; "
                                f"assigned to section {sec_no} by its number")
                sections[sec_no] = ""
            base_id = f"{doc_id}:{number}"
            seen_ids[base_id] = seen_ids.get(base_id, 0) + 1
            chunk_id = base_id if seen_ids[base_id] == 1 else f"{base_id}#{seen_ids[base_id]}"
            if seen_ids[base_id] > 1:
                warnings.append(f"{doc_id}: duplicate clause number {number}; stored as {chunk_id}")
            current = Chunk(chunk_id, doc_id, title, year, sec_no, sections[sec_no],
                            number, body, source_file)
            chunks.append(current)
        elif section_m and _looks_like_heading(int(section_m.group(1)), section_m.group(2),
                                               current_section):
            current_section = int(section_m.group(1))
            sections[str(current_section)] = section_m.group(2).strip()
            current = None  # text after a heading belongs to the heading, not the last clause
        elif current is not None:
            current.text += " " + line
        else:
            warnings.append(f"{doc_id}: text outside any clause was not indexed: {line[:80]!r}")
    return chunks


# --------------------------------------------------------------------------- folders

def ingest_folder(folder: str | Path) -> IngestReport:
    """Ingest every supported file in `folder` (sorted, so the output is
    reproducible). Bad files are recorded in report.errors and do not stop the
    run. A document whose id, or whose title and year, duplicate one already
    ingested is skipped, so the same policy in two formats is not indexed twice.
    """
    folder = Path(folder)
    if not folder.is_dir():
        raise DocumentError(f"{folder}: folder not found")
    report = IngestReport()
    seen_docs: dict[str, str] = {}
    seen_title_year: dict[tuple[str, str], str] = {}

    for path in sorted(folder.iterdir(), key=lambda p: p.name.lower()):
        if not path.is_file():
            continue
        if path.suffix.lower() not in SUPPORTED_SUFFIXES:
            report.warnings.append(f"{path.name}: skipped, unsupported file type")
            continue
        doc_id = path.stem
        if doc_id in seen_docs:
            report.warnings.append(f"{path.name}: skipped, duplicate of {seen_docs[doc_id]}")
            continue
        try:
            warnings: list[str] = []
            chunks = chunk_document(read_document(path), doc_id, path.name, warnings)
        except DocumentError as exc:
            report.errors.append({"file": path.name, "error": str(exc)})
            logger.error("%s", exc)
            continue
        if not chunks:
            report.errors.append({"file": path.name,
                                  "error": "no numbered clauses found (expected lines like '1.1 ...')"})
            continue
        key = (chunks[0].doc_title.lower(), chunks[0].year)
        if key in seen_title_year:
            report.warnings.append(f"{path.name}: skipped, same title and year as "
                                   f"{seen_title_year[key]}")
            continue
        seen_docs[doc_id] = path.name
        seen_title_year[key] = path.name
        report.warnings.extend(warnings)
        report.chunks.extend(chunks)
        report.documents.append({"file": path.name, "doc_id": doc_id,
                                 "title": chunks[0].doc_title, "year": chunks[0].year,
                                 "clauses": len(chunks)})
    for w in report.warnings:
        logger.warning("%s", w)
    return report


# --------------------------------------------------------------------------- storage

REQUIRED_FIELDS = tuple(Chunk.__dataclass_fields__)


def save_chunks(chunks: list[Chunk], out_file: str | Path) -> None:
    """Write chunks as JSON Lines (one clause per line: human-readable, diffable,
    appendable). The file is replaced atomically, so re-running ingestion
    rewrites it instead of appending duplicate records."""
    out = Path(out_file)
    out.parent.mkdir(parents=True, exist_ok=True)
    ids = [c.chunk_id for c in chunks]
    if len(ids) != len(set(ids)):
        raise ValueError("chunk ids are not unique; refusing to write the store")
    tmp = out.with_suffix(out.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")
    os.replace(tmp, out)


def load_chunks(in_file: str | Path) -> list[Chunk]:
    """Read a JSONL chunk store, failing with the line number on bad records."""
    chunks: list[Chunk] = []
    with open(in_file, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                missing = [k for k in REQUIRED_FIELDS if k not in record]
                if missing:
                    raise ValueError(f"missing fields {missing}")
                chunks.append(Chunk(**{k: str(record[k]) for k in REQUIRED_FIELDS}))
            except (json.JSONDecodeError, ValueError, TypeError) as exc:
                raise ValueError(f"{in_file}, line {line_no}: invalid chunk record ({exc})") from exc
    return chunks
