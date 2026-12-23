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


def _write_pdf(path: Path, pages: list[list[str | tuple[int, int, str]]]) -> Path:
    """Write a minimal PDF, drawing each string on its own line down the page.

    Pass `(x, y, text)` to place a string, since files need not draw top to bottom.
    """
    objects = ["<< /Type /Catalog /Pages 2 0 R >>", ""]
    objects.append("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    page_ids = []
    for lines in pages:
        shown = []
        for n, line in enumerate(lines):
            x, y, text = (72, 700 - 20 * n, line) if isinstance(line, str) else line
            text = text.replace("(", r"\(").replace(")", r"\)")
            shown.append(f"1 0 0 1 {x} {y} Tm ({text}) Tj")
        stream = f"BT /F1 12 Tf {' '.join(shown)} ET"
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


def _pdf_patent(store, tmp_path, lines):
    pdf = _write_pdf(tmp_path / "patent.pdf", [lines])
    (patent,), _ = ingest_file(pdf, store, embed=False, auto_classify=False)
    return patent


def test_ingest_pdf_title_is_the_top_line_not_the_first_drawn(store, tmp_path):
    patent = _pdf_patent(
        store,
        tmp_path,
        [(72, 40, "Page 1 of 5"), (72, 700, "Cooling plate"), (72, 680, "It has channels.")],
    )
    assert patent.title == "Cooling plate"
    assert patent.abstract == "Page 1 of 5\nIt has channels."


def test_ingest_pdf_title_keeps_a_lowered_character(store, tmp_path):
    patent = _pdf_patent(
        store,
        tmp_path,
        [(72, 700, "Method for CO"), (152, 696, "2"), (162, 700, "capture"), (72, 660, "Body.")],
    )
    assert patent.title.replace(" ", "") == "MethodforCO2capture"


FRONT_PAGE = [
    (72, 740, "US011476481B2"),
    (72, 720, "(12) United States Patent"),
    (72, 700, "(21) Appl. No.: 1"),
    (72, 680, "(22) Filed: Jan. 1, 2020"),
]


def test_ingest_pdf_patent_title_comes_from_field_54(store, tmp_path):
    lines = [(72, 640, "(54) FUEL CELL SYSTEM AND CONTROL "), (72, 620, "METHOD OF THE SAME")]
    patent = _pdf_patent(
        store, tmp_path, [*FRONT_PAGE, *lines, (72, 600, "(71) Applicant: Someone")]
    )
    assert patent.title == "FUEL CELL SYSTEM AND CONTROL METHOD OF THE SAME"
    assert "Applicant: Someone" in patent.abstract


def test_ingest_pdf_patent_title_ignores_the_next_column(store, tmp_path):
    lines = [
        (72, 640, "(54) ELECTRODE WITH "),
        (330, 640, "Publication Classification"),
        (72, 620, "CARBON FILM"),
        (330, 620, "4,837,049 A 6/1989 Byers"),
    ]
    patent = _pdf_patent(
        store, tmp_path, [*FRONT_PAGE, *lines, (72, 600, "(71) Applicant: Someone")]
    )
    assert patent.title == "ELECTRODE WITH CARBON FILM"


def test_ingest_pdf_european_patent_title_is_one_language(store, tmp_path):
    lines = [
        (72, 660, "EUROPEAN PATENT SPECIFICATION"),
        (72, 640, "(54) ANODE FOR A BATTERY "),
        (72, 620, "INCLUDING SAME"),
        (72, 600, "ANODE FUER EINE BATTERIE"),
        (72, 580, "ANODE DESTINEE A UNE BATTERIE"),
        (72, 560, "(84) Designated Contracting States"),
    ]
    patent = _pdf_patent(store, tmp_path, [*FRONT_PAGE, *lines])
    assert patent.title == "ANODE FOR A BATTERY INCLUDING SAME"


def test_ingest_pdf_german_title_drops_its_label(store, tmp_path):
    lines = [
        (72, 640, "(54) Bezeichnung: Kamera mit Platine,"),
        (72, 620, "Kamerasystem"),
        (72, 600, "(57) Zusammenfassung: Eine Kamera"),
    ]
    patent = _pdf_patent(store, tmp_path, [*FRONT_PAGE, *lines])
    assert patent.title == "Kamera mit Platine, Kamerasystem"


def test_ingest_pdf_field_54_needs_a_patent_front_page(store, tmp_path):
    patent = _pdf_patent(store, tmp_path, ["A survey of batteries", "(54) Smith et al., 2019"])
    assert patent.title == "A survey of batteries"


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
