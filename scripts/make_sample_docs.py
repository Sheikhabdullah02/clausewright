"""Regenerate the PDF and DOCX sample policies in policies/.

The sample text is the same as in the original rag_policy_assistant.py
(SAMPLE_POLICIES); only the file format differs. Run from the project root:

    python -m scripts.make_sample_docs
"""

from pathlib import Path

from tests.helpers import write_docx, write_simple_pdf

ROOT = Path(__file__).resolve().parent.parent

ACADEMIC_INTEGRITY = """Academic Integrity Policy (Sample, Academic Year 2026/27)
1. Definition
1.1 Academic misconduct includes plagiarism, collusion, fabrication of data and contract cheating.
2. Use of Generative AI
2.1 Students may only use generative AI tools in assessed work where the module specification allows it.
2.2 Any permitted use of generative AI must be declared and referenced in the submitted work.
3. Penalties
3.1 A first minor offence normally results in a written warning and a reduced mark for the work.
3.2 Serious or repeated offences are referred to the academic misconduct panel."""

# Lines are wrapped as a PDF would wrap them, to exercise multiline clauses.
EXTENUATING = """Extenuating Circumstances Policy (Sample, Academic Year 2026/27)
1. Purpose
1.1 Extenuating circumstances are serious, unexpected events outside the student's control
that affect their ability to complete assessment.
2. How to Apply
2.1 Students must submit an extenuating circumstances form with evidence within 5 working
days of the assessment deadline.
2.2 Late claims will only be accepted where there is a good reason for the delay, supported
by evidence.
3. Outcomes
3.1 If a claim is approved, the student may be given a deferral to a later date without the
late penalty.
3.2 The panel decides each claim on its own evidence. This policy does not guarantee any
outcome."""


def main() -> None:
    write_docx(ROOT / "policies" / "academic_integrity.docx", ACADEMIC_INTEGRITY.splitlines())
    write_simple_pdf(ROOT / "policies" / "extenuating_circumstances.pdf", EXTENUATING.splitlines())
    print("Wrote policies/academic_integrity.docx and policies/extenuating_circumstances.pdf")


if __name__ == "__main__":
    main()
