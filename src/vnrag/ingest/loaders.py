"""PDF, DOCX and HTML loaders. Each returns ordered paragraphs with page and section."""

import re
from collections.abc import Callable, Iterable
from pathlib import Path

import docx
import pypdfium2 as pdfium
from bs4 import BeautifulSoup, Tag

from vnrag.models import Block
from vnrag.text import clean_text, count_words


class DocumentError(ValueError):
    """The file cannot be turned into text (unsupported, corrupt or scanned)."""


_ARTICLE = re.compile(r"^Điều \d+[a-zđ]?\. ?(\S)")
_CHAPTER = re.compile(r"^(?:Chương|CHƯƠNG) [IVXLC\d]+\.?$")
_PART = re.compile(r"^(?:Mục|MỤC) \d+\.?(?: |$)")
_LIST_ITEM = re.compile(r"^(?:\d+\.|[a-zđ]\)|\(\d+\)|[-+•–]) ")
_GAZETTE_HEADER = re.compile(r"^(?:\d+ )?CÔNG BÁO/Số .+?/Ngày [\d-]+(?: \d+)?$")
_PAGE_NUMBER = re.compile(r"^(?:Trang )?\d{1,4}$")
_NUMBERED_TITLE = re.compile(r"^\d+(?:\.\d+)*\. \S")
_WIKI_NOISE = (
    "style, script, table, figure, sup.reference, .mw-editsection, .navbox, .hatnote, .thumb, "
    ".reflist, .references, .metadata, .toc, #toc, .gallery, .infobox, .noprint, .mw-empty-elt, "
    "nav, header, footer, aside"
)
_WIKI_SKIP_SECTIONS = {
    "tham khảo",
    "chú thích",
    "liên kết ngoài",
    "xem thêm",
    "đọc thêm",
    "ghi chú",
    "nguồn",
    "thư mục",
    "nguồn tham khảo",
}


def load_pdf(path: Path) -> list[Block]:
    try:
        document = pdfium.PdfDocument(path)
    except pdfium.PdfiumError as exc:
        raise DocumentError(f"{path.name}: cannot open PDF ({exc})") from exc
    try:
        pages = [clean_text(page.get_textpage().get_text_range()).split("\n") for page in document]
    finally:
        document.close()
    if not any(line for lines in pages for line in lines):
        raise DocumentError(f"{path.name}: no text layer (scanned PDF, OCR is not supported)")
    return _structure_lines(
        (line, number) for number, lines in enumerate(pages, start=1) for line in lines
    )


def _is_article_heading(line: str) -> bool:
    """ "Điều 5. Quyền ..." opens an article.

    The capital letter keeps wrapped cross-references ("... theo quy định tại\nĐiều 35. trường
    hợp ...") from being read as headings. `isupper` is used because a regex range such as à-ỹ
    also contains upper-case Vietnamese letters.
    """
    match = _ARTICLE.match(line)
    return match is not None and match.group(1).isupper()


def _structure_lines(lines: Iterable[tuple[str, int]]) -> list[Block]:
    """Undo PDF line wrapping and attach the current article to each paragraph."""
    blocks: list[Block] = []
    chapter = article = ""
    in_heading: str | None = None  # heading whose title may continue on the next line
    for line, page in lines:
        if not line or _GAZETTE_HEADER.match(line) or _PAGE_NUMBER.match(line):
            continue
        if _CHAPTER.match(line):
            chapter, article, in_heading = line, "", "chapter"
        elif _PART.match(line) and line.upper() == line.replace("Mục", "MỤC"):
            article, in_heading = "", "part"
        elif _is_article_heading(line):
            article, in_heading = line, "article"
        elif in_heading in ("chapter", "part") and line.upper() == line:
            if in_heading == "chapter":
                chapter = f"{chapter} {line}"
        elif in_heading == "article" and line[0].islower() and not _LIST_ITEM.match(line):
            article = f"{article} {line}"
        else:
            in_heading = None
            section = article or chapter
            previous = blocks[-1] if blocks else None
            continues = (
                previous is not None
                and previous.section == section
                and not _LIST_ITEM.match(line)
                and not previous.text.endswith((".", ":", ";", "./."))
            )
            # A paragraph running over a page break stays split so that pages remain exact.
            if continues and previous is not None and previous.page == page:
                previous.text = f"{previous.text} {line}"
            else:
                blocks.append(Block(text=line, page=page, section=section))
    return blocks


def load_docx(path: Path) -> list[Block]:
    """DOCX has no fixed pages, so only the section is recorded."""
    try:
        document = docx.Document(str(path))
    except Exception as exc:  # python-docx leaks zipfile, KeyError and lxml errors
        raise DocumentError(f"{path.name}: cannot open DOCX ({exc})") from exc
    blocks: list[Block] = []
    section = ""
    for item in document.iter_inner_content():
        if isinstance(item, docx.table.Table):
            for row in item.rows:
                text = " | ".join(clean_text(cell.text).replace("\n", " ") for cell in row.cells)
                if text.strip(" |"):
                    blocks.append(Block(text=text, section=section))
            continue
        text = clean_text(item.text).replace("\n", " ")
        if not text:
            continue
        style = (item.style.name or "") if item.style else ""
        bold = any(run.text.strip() for run in item.runs) and all(
            run.bold for run in item.runs if run.text.strip()
        )
        # Many Vietnamese office files fake headings with bold numbered lines.
        fake_heading = bold and _NUMBERED_TITLE.match(text) and count_words(text) <= 30
        if style.startswith(("Heading", "Title")) or fake_heading:
            section = text
        else:
            blocks.append(Block(text=text, section=section))
    return blocks


def load_html(path: Path) -> list[Block]:
    soup = BeautifulSoup(path.read_bytes(), "lxml")
    # Wikipedia pages can hold several parser outputs (e.g. coordinates); the article is the longest.
    articles = soup.select(".mw-parser-output")
    main = soup.find("main")
    root: Tag = (
        max(articles, key=lambda tag: len(tag.get_text()))
        if articles
        else (main if isinstance(main, Tag) else soup.body or soup)
    )
    for tag in root.select(_WIKI_NOISE):
        tag.decompose()
    blocks: list[Block] = []
    path_by_level: dict[int, str] = {}
    for tag in root.find_all(["h1", "h2", "h3", "h4", "p", "li", "blockquote", "dd"]):
        if not isinstance(tag, Tag):
            continue
        text = clean_text(tag.get_text()).replace("\n", " ")
        if not text:
            continue
        if tag.name in ("h1", "h2", "h3", "h4"):
            level = int(tag.name[1])
            path_by_level = {k: v for k, v in path_by_level.items() if k < level}
            path_by_level[level] = text
            continue
        if tag.find_parent(["li", "blockquote", "dd"]) is not None:
            continue  # already included in the parent's text
        titles = [v for k, v in sorted(path_by_level.items()) if k > 1]
        if titles and titles[0].lower() in _WIKI_SKIP_SECTIONS:
            continue
        blocks.append(Block(text=text, section=" › ".join(titles)))
    return blocks


LOADERS: dict[str, Callable[[Path], list[Block]]] = {
    ".pdf": load_pdf,
    ".docx": load_docx,
    ".html": load_html,
    ".htm": load_html,
}


def load_document(path: Path) -> list[Block]:
    loader = LOADERS.get(path.suffix.lower())
    if loader is None:
        supported = ", ".join(sorted(LOADERS))
        raise DocumentError(f"{path.name}: unsupported file type (supported: {supported})")
    blocks = loader(path)
    if not blocks:
        raise DocumentError(f"{path.name}: no text found")
    return blocks
