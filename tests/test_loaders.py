import unicodedata

import docx
import pytest

from vnrag.ingest.loaders import DocumentError, _structure_lines, load_document


def test_pdf_lines_become_articles_with_exact_pages():
    lines = [
        ("CÔNG BÁO/Số 993 + 994/Ngày 26-12-2019 3", 1),
        ("Chương I", 1),
        ("NHỮNG QUY ĐỊNH CHUNG", 1),
        ("Điều 1. Phạm vi điều chỉnh", 1),
        ("Bộ luật này quy định tiêu chuẩn", 1),
        ("lao động.", 1),
        ("4 CÔNG BÁO/Số 993 + 994/Ngày 26-12-2019", 2),
        ("Điều 2. Đối tượng áp dụng", 2),
        ("1. Người lao động.", 2),
    ]
    blocks = _structure_lines(lines)
    assert [(b.text, b.page, b.section) for b in blocks] == [
        ("Bộ luật này quy định tiêu chuẩn lao động.", 1, "Điều 1. Phạm vi điều chỉnh"),
        ("1. Người lao động.", 2, "Điều 2. Đối tượng áp dụng"),
    ]


def test_wrapped_cross_reference_is_not_a_heading():
    blocks = _structure_lines(
        [
            ("Điều 40. Nghĩa vụ", 1),
            ("Thực hiện theo quy định tại", 1),
            ("Điều 35 của Bộ luật này.", 1),
        ]
    )
    assert len(blocks) == 1
    assert blocks[0].section == "Điều 40. Nghĩa vụ"
    assert blocks[0].text.endswith("Điều 35 của Bộ luật này.")


def test_long_article_title_continues_on_next_line():
    blocks = _structure_lines(
        [
            ("Điều 72. Thương lượng tập thể", 1),
            ("ngành, nhiều doanh nghiệp", 1),
            ("1. Nguyên tắc.", 1),
        ]
    )
    assert blocks[0].section == "Điều 72. Thương lượng tập thể ngành, nhiều doanh nghiệp"


def test_bare_part_line_is_not_body_text():
    blocks = _structure_lines(
        [
            ("Chương VII", 1),
            ("THỜI GIỜ", 1),
            ("Mục 1", 1),
            ("GIỜ LÀM", 1),
            ("Điều 105. Thời giờ", 1),
            ("1. A.", 1),
        ]
    )
    assert [b.text for b in blocks] == ["1. A."]


def test_docx_bold_numbered_line_is_a_section_and_text_is_nfc(tmp_path):
    document = docx.Document()
    document.add_paragraph().add_run("1. Giá trị sử dụng").bold = True
    document.add_paragraph(unicodedata.normalize("NFD", "Thẻ căn cước có giá trị."))
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text, table.cell(0, 1).text = "Tuổi", "14"
    path = tmp_path / "a.docx"
    document.save(str(path))
    blocks = load_document(path)
    assert [(b.text, b.section, b.page) for b in blocks] == [
        ("Thẻ căn cước có giá trị.", "1. Giá trị sử dụng", None),
        ("Tuổi | 14", "1. Giá trị sử dụng", None),
    ]


def test_html_keeps_section_path_and_drops_noise(tmp_path):
    path = tmp_path / "a.html"
    path.write_text(
        """<html><body><div class="mw-parser-output">20°54′B</div>
        <div class="mw-parser-output"><p>Mở đầu<sup class="reference">[1]</sup>.</p>
        <h2>Lịch sử</h2><h3>Thời Lý</h3><p>Dựng năm 1070.</p><ul><li>Ý một</li></ul>
        <table><tr><td>bảng</td></tr></table><h2>Tham khảo</h2><p>Bỏ qua</p></div></body></html>""",
        encoding="utf-8",
    )
    assert [(b.section, b.text) for b in load_document(path)] == [
        ("", "Mở đầu."),
        ("Lịch sử › Thời Lý", "Dựng năm 1070."),
        ("Lịch sử › Thời Lý", "Ý một"),
    ]


@pytest.mark.parametrize("name", ["a.txt", "broken.pdf", "broken.docx", "empty.html"])
def test_unusable_files_raise_document_error(tmp_path, name):
    path = tmp_path / name
    path.write_bytes(b"" if name == "empty.html" else b"not a real document")
    with pytest.raises(DocumentError):
        load_document(path)


def test_pdf_without_text_layer_is_rejected(tmp_path):
    import pypdfium2 as pdfium

    document = pdfium.PdfDocument.new()
    document.new_page(200, 200)
    path = tmp_path / "scan.pdf"
    document.save(path)
    with pytest.raises(DocumentError, match="OCR"):
        load_document(path)
