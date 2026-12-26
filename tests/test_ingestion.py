"""Ingestion, chunking and chunk-store tests (TXT, PDF, DOCX)."""

import json
import tempfile
import unittest
from pathlib import Path

from clausewright.ingestion import (Chunk, DocumentError, chunk_document, extract_year,
                                  ingest_folder, load_chunks, read_document, save_chunks)
from tests.helpers import write_docx, write_simple_pdf

ROOT = Path(__file__).resolve().parent.parent

# The original test fixture, kept unchanged.
SAMPLE = """Test Policy (Sample, Academic Year 2026/27)

1. Deadlines
1.1 Work is due on Friday.
1.2 Late work is capped
at 40%.
"""


class TempDirCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()


class TestReadDocument(TempDirCase):
    def test_txt_extraction(self):
        p = self.dir / "a.txt"
        p.write_text(SAMPLE, encoding="utf-8")
        self.assertIn("Work is due on Friday.", read_document(p))

    def test_pdf_extraction(self):
        p = self.dir / "a.pdf"
        write_simple_pdf(p, SAMPLE.splitlines())
        self.assertIn("Work is due on Friday.", read_document(p))

    def test_docx_extraction(self):
        p = self.dir / "a.docx"
        write_docx(p, SAMPLE.splitlines())
        self.assertIn("Work is due on Friday.", read_document(p))

    def test_unsupported_format(self):
        p = self.dir / "a.rtf"
        p.write_text("x", encoding="utf-8")
        with self.assertRaisesRegex(DocumentError, "unsupported file type"):
            read_document(p)

    def test_missing_file(self):
        with self.assertRaisesRegex(DocumentError, "file not found"):
            read_document(self.dir / "nope.txt")

    def test_empty_txt(self):
        p = self.dir / "a.txt"
        p.write_text("   \n\n", encoding="utf-8")
        with self.assertRaisesRegex(DocumentError, "no extractable text"):
            read_document(p)

    def test_pdf_without_text_layer_is_reported_not_ocrd(self):
        p = self.dir / "scan.pdf"
        write_simple_pdf(p, [])
        with self.assertRaisesRegex(DocumentError, "OCR is not supported"):
            read_document(p)

    def test_corrupted_pdf(self):
        p = self.dir / "bad.pdf"
        p.write_bytes(b"%PDF-1.4 this is not really a pdf")
        with self.assertRaises(DocumentError):
            read_document(p)

    def test_corrupted_docx(self):
        p = self.dir / "bad.docx"
        p.write_bytes(b"not a zip file")
        with self.assertRaisesRegex(DocumentError, "could not read DOCX"):
            read_document(p)

    def test_invalid_utf8_txt(self):
        p = self.dir / "a.txt"
        p.write_bytes(b"\xff\xfe\xfa bad")
        with self.assertRaisesRegex(DocumentError, "UTF-8"):
            read_document(p)


class TestChunking(unittest.TestCase):
    def test_clause_split_and_metadata(self):  # original test, updated to the new fields
        chunks = chunk_document(SAMPLE, "test_policy", "test_policy.txt")
        self.assertEqual([c.clause for c in chunks], ["1.1", "1.2"])
        c = chunks[0]
        self.assertEqual((c.year, c.section_number, c.section_title), ("2026/27", "1", "Deadlines"))
        self.assertEqual((c.doc_title, c.source_file), ("Test Policy", "test_policy.txt"))
        self.assertEqual(c.chunk_id, "test_policy:1.1")

    def test_wrapped_line_joins_previous_clause(self):  # original test
        self.assertEqual(chunk_document(SAMPLE, "t")[1].text, "Late work is capped at 40%.")

    def test_wrapped_line_starting_with_digit_is_kept(self):
        # The original code silently dropped continuation lines starting with a digit.
        text = "P (2026/27)\n1. Rules\n1.1 Claims must be made within\n5 working days of the deadline.\n"
        self.assertEqual(chunk_document(text, "p")[0].text,
                         "Claims must be made within 5 working days of the deadline.")

    def test_lowercase_numbered_wrap_is_not_a_heading(self):
        text = "P (2026/27)\n1. Rules\n1.1 Submit within\n5 working days\nof the deadline.\n"
        chunks = chunk_document(text, "p")
        self.assertEqual(chunks[0].section_title, "Rules")
        self.assertIn("5 working days of the deadline", chunks[0].text)

    def test_section_association_uses_clause_number(self):
        # Heading for section 2 is missing: clause 2.1 must not inherit section 1.
        text = "P (2026/27)\n1. Deadlines\n1.1 A.\n2.1 B.\n"
        warnings: list[str] = []
        chunks = chunk_document(text, "p", warnings=warnings)
        self.assertEqual((chunks[1].section_number, chunks[1].section_title), ("2", ""))
        self.assertTrue(any("no section heading" in w for w in warnings))
        self.assertIn("Section 2, Clause 2.1", chunks[1].citation())

    def test_different_numbering_patterns(self):
        text = ("P (2026/27)\nSection 1: General Rules\n1.1. Dot after number.\n"
                "1.2) Bracket after number.\nClause 1.3 Prefixed with Clause.\n"
                "1.3.1 Sub-clause text.\n2) Second Part\n2.1 Under section two.\n")
        chunks = chunk_document(text, "p")
        self.assertEqual([c.clause for c in chunks], ["1.1", "1.2", "1.3", "1.3.1", "2.1"])
        self.assertEqual(chunks[0].section_title, "General Rules")
        self.assertEqual(chunks[4].section_title, "Second Part")
        self.assertEqual(chunks[0].text, "Dot after number.")

    def test_year_formats_and_missing_year(self):
        self.assertEqual(extract_year(["Policy 2025-26"]), "2025/26")
        self.assertEqual(extract_year(["Policy 2025/2026"]), "2025/26")
        self.assertEqual(extract_year(["Policy 2025/27"]), "unknown")  # not consecutive years
        warnings: list[str] = []
        chunks = chunk_document("Policy\n1. A\n1.1 Text.\n", "p", warnings=warnings)
        self.assertEqual(chunks[0].year, "unknown")
        self.assertTrue(any("no academic year" in w for w in warnings))

    def test_missing_title_falls_back_to_file_stem(self):
        chunks = chunk_document("1. Rules\n1.1 Text.\n", "late_work_policy")
        self.assertEqual(chunks[0].doc_title, "Late Work Policy")
        self.assertEqual(chunks[0].section_title, "Rules")

    def test_unique_ids_for_duplicate_clause_numbers(self):
        chunks = chunk_document("P (2026/27)\n1. A\n1.1 One.\n1.1 Again.\n", "p")
        self.assertEqual([c.chunk_id for c in chunks], ["p:1.1", "p:1.1#2"])

    def test_text_outside_clauses_is_reported(self):
        warnings: list[str] = []
        chunk_document("P (2026/27)\nApproved by Senate\n1. A\n1.1 Text.\n", "p", warnings=warnings)
        self.assertTrue(any("Approved by Senate" in w for w in warnings))

    def test_chunking_is_reproducible(self):
        self.assertEqual(chunk_document(SAMPLE, "t"), chunk_document(SAMPLE, "t"))


class TestFolderAndStore(TempDirCase):
    def test_sample_policies_ingest_count(self):  # original count of 17 clauses kept
        report = ingest_folder(ROOT / "policies")
        self.assertEqual(len(report.chunks), 17)
        self.assertEqual(report.errors, [])
        self.assertEqual({d["file"] for d in report.documents},
                         {"assessment_policy.txt", "academic_integrity.docx",
                          "extenuating_circumstances.pdf"})
        self.assertTrue(all(c.year == "2026/27" for c in report.chunks))

    def test_bad_file_does_not_stop_ingestion(self):
        (self.dir / "good.txt").write_text(SAMPLE, encoding="utf-8")
        (self.dir / "empty.txt").write_text("", encoding="utf-8")
        (self.dir / "notes.md").write_text("x", encoding="utf-8")
        report = ingest_folder(self.dir)
        self.assertEqual(len(report.chunks), 2)
        self.assertEqual([e["file"] for e in report.errors], ["empty.txt"])
        self.assertTrue(any("notes.md" in w for w in report.warnings))

    def test_document_without_clauses_is_an_error(self):
        (self.dir / "a.txt").write_text("Just a paragraph of prose.", encoding="utf-8")
        self.assertIn("no numbered clauses", ingest_folder(self.dir).errors[0]["error"])

    def test_duplicate_documents_are_skipped(self):
        (self.dir / "policy.txt").write_text(SAMPLE, encoding="utf-8")
        write_docx(self.dir / "policy.docx", SAMPLE.splitlines())       # same stem
        write_docx(self.dir / "copy_of_policy.docx", SAMPLE.splitlines())  # same title + year
        report = ingest_folder(self.dir)
        self.assertEqual(len(report.chunks), 2)
        self.assertEqual(len([w for w in report.warnings if "skipped" in w]), 2)

    def test_store_round_trip_and_rerun_does_not_duplicate(self):
        chunks = chunk_document(SAMPLE, "t", "t.txt")
        store = self.dir / "chunks.jsonl"
        save_chunks(chunks, store)
        save_chunks(chunks, store)
        self.assertEqual(load_chunks(store), chunks)
        self.assertEqual(len(store.read_text(encoding="utf-8").splitlines()), 2)

    def test_store_rejects_duplicate_ids(self):
        c = chunk_document(SAMPLE, "t")[0]
        with self.assertRaises(ValueError):
            save_chunks([c, c], self.dir / "x.jsonl")

    def test_malformed_store_reports_line(self):
        store = self.dir / "x.jsonl"
        good = json.dumps(Chunk("a:1.1", "a", "A", "2026/27", "1", "S", "1.1", "t", "a.txt").__dict__)
        store.write_text(good + "\n{broken\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "line 2"):
            load_chunks(store)


if __name__ == "__main__":
    unittest.main()
