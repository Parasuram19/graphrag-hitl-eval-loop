import io
import os
import re
import tempfile
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class ParsedDocument:
    markdown: str
    parser_used: str
    tables_count: int = 0
    sections: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


class _HTMLTableParser(HTMLParser):
    """Lightweight HTML table parser to convert Unstructured text_as_html into Markdown tables."""

    def __init__(self):
        super().__init__()
        self.rows: List[List[str]] = []
        self._current_row: Optional[List[str]] = None
        self._current_cell: Optional[List[str]] = None
        self._in_cell = False

    def handle_starttag(self, tag: str, attrs):
        tag = tag.lower()
        if tag == "tr":
            self._current_row = []
        elif tag in ("td", "th") and self._current_row is not None:
            self._in_cell = True
            self._current_cell = []

    def handle_data(self, data: str):
        if self._in_cell and self._current_cell is not None:
            self._current_cell.append(data)

    def handle_endtag(self, tag: str):
        tag = tag.lower()
        if tag in ("td", "th") and self._in_cell:
            cell_text = " ".join("".join(self._current_cell or []).split())
            cell_text = cell_text.replace("|", "\\|")
            if self._current_row is not None:
                self._current_row.append(cell_text)
            self._in_cell = False
            self._current_cell = None
        elif tag == "tr" and self._current_row is not None:
            if any(c != "" for c in self._current_row):
                self.rows.append(self._current_row)
            self._current_row = None


def html_table_to_markdown(html_str: str) -> str:
    """Convert an HTML <table> string into a GitHub-Flavored Markdown table."""
    parser = _HTMLTableParser()
    parser.feed(html_str or "")
    rows = parser.rows
    if not rows:
        return ""

    col_count = max(len(r) for r in rows)
    normalized = [r + [""] * (col_count - len(r)) for r in rows]

    header = "| " + " | ".join(normalized[0]) + " |"
    separator = "| " + " | ".join(["---"] * col_count) + " |"
    body = ["| " + " | ".join(r) + " |" for r in normalized[1:]]
    return "\n".join([header, separator, *body])


class DocumentParserService:
    """
    Structure-aware document parser supporting PDF, DOCX, DOC, TXT, MD, and HTML.
    Uses Docling as the primary structure-aware parser and Unstructured for
    complementary element-level parsing, outputting Markdown with preserved
    heading hierarchy and Markdown tables.
    """

    SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".doc", ".txt", ".md", ".markdown", ".html", ".htm"}

    def parse_bytes(
        self,
        file_bytes: bytes,
        filename: str,
        parser_preference: str = "auto",
    ) -> ParsedDocument:
        ext = Path(filename or "").suffix.lower()
        if ext and ext not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type '{ext}'. Supported types: {sorted(self.SUPPORTED_EXTENSIONS)}"
            )

        if ext in {".txt", ".md", ".markdown"}:
            text = file_bytes.decode("utf-8", errors="replace").strip()
            return ParsedDocument(
                markdown=text,
                parser_used="plain_markdown",
                tables_count=self._count_markdown_tables(text),
                sections=self._extract_markdown_headings(text),
            )

        preference = (parser_preference or "auto").lower()

        with tempfile.NamedTemporaryFile(delete=False, suffix=ext or ".bin") as tmp:
            tmp.write(file_bytes)
            tmp_path = tmp.name

        try:
            if preference == "unstructured":
                return self._parse_with_fallback_chain(
                    tmp_path, ext, [self._parse_with_unstructured, self._parse_with_docling, self._parse_with_basic_fallback]
                )

            # Default ('auto' or 'docling'): Docling first -> Unstructured -> basic pypdf/python-docx
            return self._parse_with_fallback_chain(
                tmp_path, ext, [self._parse_with_docling, self._parse_with_unstructured, self._parse_with_basic_fallback]
            )
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    def _parse_with_fallback_chain(self, file_path: str, ext: str, parsers) -> ParsedDocument:
        errors: List[str] = []
        for parser_fn in parsers:
            try:
                parsed = parser_fn(file_path, ext)
                if parsed and parsed.markdown.strip():
                    return parsed
            except Exception as exc:
                errors.append(f"{parser_fn.__name__}: {exc}")

        raise RuntimeError(
            f"All document parsers failed for '{ext}': " + " | ".join(errors)
        )

    def _parse_with_docling(self, file_path: str, ext: str) -> ParsedDocument:
        from docling.document_converter import DocumentConverter

        converter = DocumentConverter()
        result = converter.convert(file_path)
        doc = result.document
        markdown = doc.export_to_markdown() or ""
        tables_count = len(getattr(doc, "tables", []) or [])
        if tables_count == 0:
            tables_count = self._count_markdown_tables(markdown)

        return ParsedDocument(
            markdown=markdown.strip(),
            parser_used="docling",
            tables_count=tables_count,
            sections=self._extract_markdown_headings(markdown),
            metadata={"docling_pages": len(getattr(doc, "pages", {}) or {})},
        )

    def _parse_with_unstructured(self, file_path: str, ext: str) -> ParsedDocument:
        from unstructured.partition.auto import partition

        elements = partition(filename=file_path)
        md_blocks: List[str] = []
        tables_count = 0

        for el in elements:
            category = getattr(el, "category", "") or el.__class__.__name__
            text = (getattr(el, "text", None) or str(el)).strip()
            meta = getattr(el, "metadata", None)

            if category == "Table":
                html_table = getattr(meta, "text_as_html", None) if meta else None
                md_table = html_table_to_markdown(html_table) if html_table else ""
                if md_table:
                    md_blocks.append(md_table)
                elif text:
                    md_blocks.append(text)
                tables_count += 1
            elif category == "Title":
                depth = getattr(meta, "category_depth", None) if meta else None
                level = min(max(int(depth) + 1, 1), 4) if isinstance(depth, int) else 2
                md_blocks.append(f"{'#' * level} {text}")
            elif category == "ListItem":
                md_blocks.append(f"- {text}")
            elif text:
                md_blocks.append(text)

        markdown = "\n\n".join(md_blocks).strip()
        return ParsedDocument(
            markdown=markdown,
            parser_used="unstructured",
            tables_count=tables_count or self._count_markdown_tables(markdown),
            sections=self._extract_markdown_headings(markdown),
            metadata={"unstructured_elements": len(elements)},
        )

    def _parse_with_basic_fallback(self, file_path: str, ext: str) -> ParsedDocument:
        """Lightweight fallback using python-docx / pypdf preserving headings and Markdown tables."""
        if ext == ".docx":
            import docx

            doc = docx.Document(file_path)
            blocks: List[str] = []
            tables_count = 0

            # Preserve document body order (paragraphs and tables)
            from docx.oxml.table import CT_Tbl
            from docx.oxml.text.paragraph import CT_P
            from docx.table import Table
            from docx.text.paragraph import Paragraph

            for child in doc.element.body.iterchildren():
                if isinstance(child, CT_P):
                    para = Paragraph(child, doc)
                    text = para.text.strip()
                    if not text:
                        continue
                    style_name = (para.style.name if para.style else "") or ""
                    if style_name.startswith("Heading"):
                        m = re.search(r"(\d+)", style_name)
                        level = min(int(m.group(1)), 4) if m else 2
                        blocks.append(f"{'#' * level} {text}")
                    elif "List" in style_name:
                        blocks.append(f"- {text}")
                    else:
                        blocks.append(text)
                elif isinstance(child, CT_Tbl):
                    table = Table(child, doc)
                    rows = []
                    for row in table.rows:
                        cells = [" ".join(c.text.split()).replace("|", "\\|") for c in row.cells]
                        rows.append(cells)
                    if rows:
                        col_count = max(len(r) for r in rows)
                        norm = [r + [""] * (col_count - len(r)) for r in rows]
                        header = "| " + " | ".join(norm[0]) + " |"
                        sep = "| " + " | ".join(["---"] * col_count) + " |"
                        body = ["| " + " | ".join(r) + " |" for r in norm[1:]]
                        blocks.append("\n".join([header, sep, *body]))
                        tables_count += 1

            markdown = "\n\n".join(blocks).strip()
            return ParsedDocument(
                markdown=markdown,
                parser_used="python_docx_fallback",
                tables_count=tables_count,
                sections=self._extract_markdown_headings(markdown),
            )

        if ext == ".pdf":
            from pypdf import PdfReader

            reader = PdfReader(file_path)
            pages_md = []
            for idx, page in enumerate(reader.pages, start=1):
                page_text = (page.extract_text() or "").strip()
                if page_text:
                    pages_md.append(f"## Page {idx}\n\n{page_text}")
            markdown = "\n\n".join(pages_md).strip()
            return ParsedDocument(
                markdown=markdown,
                parser_used="pypdf_fallback",
                tables_count=self._count_markdown_tables(markdown),
                sections=self._extract_markdown_headings(markdown),
                metadata={"pages": len(reader.pages)},
            )

        raise ValueError(f"No basic fallback parser available for '{ext}'.")

    @staticmethod
    def _extract_markdown_headings(markdown: str) -> List[str]:
        headings = []
        for line in (markdown or "").splitlines():
            stripped = line.strip()
            if stripped.startswith("#"):
                heading = re.sub(r"^#+\s*", "", stripped).strip()
                if heading:
                    headings.append(heading)
        return headings

    @staticmethod
    def _count_markdown_tables(markdown: str) -> int:
        count = 0
        in_table = False
        for line in (markdown or "").splitlines():
            stripped = line.strip()
            if stripped.startswith("|") and stripped.endswith("|") and "|" in stripped[1:-1]:
                if not in_table:
                    count += 1
                    in_table = True
            else:
                in_table = False
        return count
