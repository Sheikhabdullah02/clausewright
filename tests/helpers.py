"""Test helpers: a minimal PDF writer (no extra dependency) and a DOCX writer."""

from __future__ import annotations

from pathlib import Path


def _pdf_escape(line: str) -> str:
    return line.replace("\\", "\\\\").replace("(", "\(").replace(")", "\)")


def write_simple_pdf(path: str | Path, lines: list[str], lines_per_page: int = 50) -> None:
    """Write a text-layer PDF (Helvetica, one text line per entry).

    Pass lines=[] to produce a valid PDF with one blank page, which behaves
    like a scanned PDF with no text layer."""
    pages = [lines[i:i + lines_per_page] for i in range(0, len(lines), lines_per_page)] or [[]]
    objects: list[str] = ["<< /Type /Catalog /Pages 2 0 R >>", ""]  # pages dict filled below
    font_id = 3
    objects.append("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    kids = []
    for page_lines in pages:
        body = "BT /F1 11 Tf 50 800 Td 14 TL\n" + "".join(
            f"({_pdf_escape(ln)}) Tj T*\n" for ln in page_lines) + "ET"
        objects.append(f"<< /Length {len(body.encode('latin-1'))} >>\nstream\n{body}\nendstream")
        content_id = len(objects)
        objects.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
                       f"/Contents {content_id} 0 R /Resources << /Font << /F1 {font_id} 0 R >> >> >>")
        kids.append(f"{len(objects)} 0 R")
    objects[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>"

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, obj in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n{obj}\nendobj\n".encode("latin-1")
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("latin-1")
    out += "".join(f"{o:010d} 00000 n \n" for o in offsets).encode("latin-1")
    out += (f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref}\n%%EOF\n").encode("latin-1")
    Path(path).write_bytes(bytes(out))


def write_docx(path: str | Path, lines: list[str]) -> None:
    from docx import Document
    doc = Document()
    for ln in lines:
        doc.add_paragraph(ln)
    doc.save(str(path))
