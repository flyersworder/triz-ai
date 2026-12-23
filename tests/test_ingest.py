"""Tests for patent ingestion."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from triz_ai.llm.client import ContradictionPair, PatentClassification
from triz_ai.patents.ingest import ingest_directory, ingest_file
from triz_ai.patents.store import PatentStore

FIXTURES = Path(__file__).parent / "fixtures" / "sample_patents"


@pytest.fixture
def store(tmp_path):
    db_path = tmp_path / "test.db"
    s = PatentStore(db_path=db_path)
    s.init_db()
    yield s
    s.close()


def test_ingest_txt(store):
    patents, classified = ingest_file(
        FIXTURES / "battery_thermal.txt", store, embed=False, auto_classify=False
    )
    assert len(patents) == 1
    assert classified == 0
    assert "Thermal Management" in patents[0].title
    retrieved = store.get_patent(patents[0].id)
    assert retrieved is not None


def test_ingest_json(store):
    patents, classified = ingest_file(
        FIXTURES / "batch_patents.json", store, embed=False, auto_classify=False
    )
    assert len(patents) == 3
    assert classified == 0
    assert patents[0].id == "US2024001234"
    assert patents[0].domain == "battery technology"
    for p in patents:
        assert store.get_patent(p.id) is not None


def _write_pdf(path: Path, pages: list[list[str]]) -> Path:
    """Write a minimal PDF with one text line per string."""
    objects = ["<< /Type /Catalog /Pages 2 0 R >>", ""]
    objects.append("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    page_ids = []
    for lines in pages:
        shown = " ".join(f"({line}) Tj 0 -20 Td" for line in lines)
        stream = f"BT /F1 12 Tf 72 700 Td {shown} ET"
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {len(objects)} 0 R "
            "/Resources << /Font << /F1 3 0 R >> >> >>"
        )
        page_ids.append(len(objects))
    kids = " ".join(f"{i} 0 R" for i in page_ids)
    objects[1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>"

    out, offsets = b"%PDF-1.4\n", []
    for i, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n{body}\nendobj\n".encode()
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{offset:010} 00000 n \n".encode() for offset in offsets)
    out += f"trailer << /Size {len(objects) + 1} /Root 1 0 R >>\n".encode()
    path.write_bytes(out + f"startxref\n{xref}\n%%EOF".encode())
    return path


def test_ingest_pdf_reads_title_and_all_pages(store, tmp_path):
    pdf = _write_pdf(
        tmp_path / "patent.pdf",
        [
            ["Cooling plate for battery packs", "A plate with microchannels."],
            ["Second page text."],
        ],
    )
    (patent,), _ = ingest_file(pdf, store, embed=False, auto_classify=False)
    assert patent.title == "Cooling plate for battery packs"
    assert patent.abstract == "A plate with microchannels.\nSecond page text."


def test_ingest_pdf_keeps_line_end_hyphens(store, tmp_path):
    pdf = _write_pdf(tmp_path / "patent.pdf", [["Title", "a high-", "voltage switch"]])
    (patent,), _ = ingest_file(pdf, store, embed=False, auto_classify=False)
    assert patent.abstract == "a high-voltage switch"


def test_ingest_pdf_without_text_is_skipped(store, tmp_path, caplog):
    pdf = _write_pdf(tmp_path / "scan.pdf", [[]])
    patents, _ = ingest_file(pdf, store, embed=False, auto_classify=False)
    assert patents == []
    assert "No text extracted" in caplog.text


def test_ingest_directory(store):
    patents, classified = ingest_directory(FIXTURES, store, embed=False, auto_classify=False)
    # 3 txt files + 3 json patents = 6 patents
    assert len(patents) == 6
    assert classified == 0
    all_patents = store.get_all_patents()
    assert len(all_patents) == 6


def test_ingest_unsupported_file(store, tmp_path):
    unsupported = tmp_path / "test.docx"
    unsupported.write_text("test")
    with pytest.raises(ValueError, match="Unsupported"):
        ingest_file(unsupported, store, embed=False, auto_classify=False)


def test_ingest_missing_file(store):
    with pytest.raises(FileNotFoundError):
        ingest_file(Path("/nonexistent/file.txt"), store, embed=False, auto_classify=False)


def test_ingest_with_classify(store):
    """Auto-classification happens during ingestion when enabled."""
    mock_llm = MagicMock()
    mock_llm.classify_patent.return_value = PatentClassification(
        principle_ids=[1, 14],
        contradiction=ContradictionPair(improving=9, worsening=1),
        confidence=0.85,
        reasoning="Uses segmentation",
    )
    mock_llm.get_embedding.return_value = None

    patents, classified = ingest_file(
        FIXTURES / "battery_thermal.txt",
        store,
        llm_client=mock_llm,
        embed=False,
        auto_classify=True,
    )
    assert len(patents) == 1
    assert classified == 1
    mock_llm.classify_patent.assert_called_once()

    # Verify classification was stored
    classification = store.get_classification(patents[0].id)
    assert classification is not None
    assert classification.principle_ids == [1, 14]


def test_ingest_classify_failure_does_not_block(store):
    """Classification failure should not block ingestion."""
    mock_llm = MagicMock()
    mock_llm.classify_patent.side_effect = RuntimeError("LLM error")
    mock_llm.get_embedding.return_value = None

    patents, classified = ingest_file(
        FIXTURES / "battery_thermal.txt",
        store,
        llm_client=mock_llm,
        embed=False,
        auto_classify=True,
    )
    assert len(patents) == 1
    assert classified == 0
    # Patent was still ingested despite classification failure
    assert store.get_patent(patents[0].id) is not None


def test_ingest_embedding_failure_reports_reason(store, caplog):
    """The patent is kept, but the warning must say why it is not searchable."""
    mock_llm = MagicMock()
    mock_llm.get_embedding.side_effect = RuntimeError("embedding model withdrawn")

    with caplog.at_level("WARNING", logger="triz_ai.patents.ingest"):
        patents, _ = ingest_file(
            FIXTURES / "battery_thermal.txt", store, llm_client=mock_llm, auto_classify=False
        )

    assert store.get_patent(patents[0].id) is not None
    assert "embedding model withdrawn" in caplog.text
