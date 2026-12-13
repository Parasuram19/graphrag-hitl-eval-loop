import re
from typing import Any, Dict, List

from app.config import Settings


class ChunkingService:
    def __init__(self, settings: Settings):
        self.settings = settings

    def split_text(self, text: str) -> list[str]:
        normalized = " ".join((text or "").split())
        if not normalized:
            return []

        size = max(50, self.settings.chunk_size)
        overlap = max(0, min(self.settings.chunk_overlap, size // 2))
        step = max(1, size - overlap)

        chunks = []
        for start in range(0, len(normalized), step):
            chunk = normalized[start : start + size].strip()
            if chunk:
                chunks.append(chunk)
            if start + size >= len(normalized):
                break

        return chunks

    def split_structured_markdown(self, markdown: str) -> List[Dict[str, Any]]:
        """
        Structure-aware chunker for Markdown documents:
        - Preserves heading hierarchy (e.g. 'Section > Subsection')
        - Keeps Markdown tables (| ... |) intact as atomic blocks when possible
        - Splits oversized sections/tables cleanly while repeating table headers
        """
        if not (markdown or "").strip():
            return []

        max_size = max(150, self.settings.chunk_size)
        heading_stack: List[tuple[int, str]] = []
        blocks: List[Dict[str, Any]] = []

        lines = markdown.splitlines()
        i = 0
        current_para: List[str] = []

        def current_section_path() -> str:
            return " > ".join(title for _, title in heading_stack)

        def flush_para():
            if current_para:
                text = "\n".join(current_para).strip()
                if text:
                    blocks.append(
                        {
                            "section_path": current_section_path(),
                            "is_table": False,
                            "text": text,
                        }
                    )
                current_para.clear()

        while i < len(lines):
            line = lines[i]
            stripped = line.strip()

            # Heading line
            heading_match = re.match(r"^(#{1,6})\s+(.+)$", stripped)
            if heading_match:
                flush_para()
                level = len(heading_match.group(1))
                title = heading_match.group(2).strip()
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, title))
                i += 1
                continue

            # Markdown table block
            if stripped.startswith("|") and stripped.endswith("|") and "|" in stripped[1:-1]:
                flush_para()
                table_lines = []
                while i < len(lines):
                    t_line = lines[i].strip()
                    if t_line.startswith("|") and t_line.endswith("|") and "|" in t_line[1:-1]:
                        table_lines.append(t_line)
                        i += 1
                    else:
                        break
                blocks.append(
                    {
                        "section_path": current_section_path(),
                        "is_table": True,
                        "text": "\n".join(table_lines),
                    }
                )
                continue

            # Blank line separates paragraphs
            if not stripped:
                flush_para()
                i += 1
                continue

            current_para.append(line.rstrip())
            i += 1

        flush_para()

        # Pack blocks from the same section into chunks up to max_size, keeping tables atomic
        chunks: List[Dict[str, Any]] = []
        buf_text = ""
        buf_section = ""
        buf_has_table = False

        def emit_buf():
            nonlocal buf_text, buf_section, buf_has_table
            if buf_text.strip():
                prefix = f"[Section: {buf_section}]\n" if buf_section else ""
                chunks.append(
                    {
                        "content": f"{prefix}{buf_text.strip()}",
                        "section_path": buf_section,
                        "contains_table": buf_has_table,
                    }
                )
            buf_text = ""
            buf_has_table = False

        for block in blocks:
            sec = block["section_path"]
            txt = block["text"]
            is_table = block["is_table"]

            # If a single table is larger than max_size, split by rows repeating header+sep
            if is_table and len(txt) > max_size:
                emit_buf()
                for table_part in self._split_large_table(txt, max_size):
                    prefix = f"[Section: {sec}]\n" if sec else ""
                    chunks.append(
                        {
                            "content": f"{prefix}{table_part}",
                            "section_path": sec,
                            "contains_table": True,
                        }
                    )
                continue

            # If a single prose block is larger than max_size, flush and split with overlap
            if not is_table and len(txt) > max_size:
                emit_buf()
                for part in self.split_text(txt):
                    prefix = f"[Section: {sec}]\n" if sec else ""
                    chunks.append(
                        {
                            "content": f"{prefix}{part}",
                            "section_path": sec,
                            "contains_table": False,
                        }
                    )
                continue

            candidate = f"{buf_text}\n\n{txt}".strip() if buf_text else txt
            if buf_text and (sec != buf_section or len(candidate) > max_size):
                emit_buf()
                buf_section = sec
                buf_text = txt
                buf_has_table = is_table
            else:
                buf_section = sec
                buf_text = candidate
                buf_has_table = buf_has_table or is_table

        emit_buf()
        return chunks

    @staticmethod
    def _split_large_table(table_md: str, max_size: int) -> List[str]:
        lines = [ln for ln in table_md.splitlines() if ln.strip()]
        if len(lines) <= 2:
            return [table_md]

        header = lines[:2]  # header row + separator row
        header_block = "\n".join(header)
        parts: List[str] = []
        current_rows: List[str] = []

        for row in lines[2:]:
            candidate = "\n".join([header_block, *current_rows, row])
            if current_rows and len(candidate) > max_size:
                parts.append("\n".join([header_block, *current_rows]))
                current_rows = [row]
            else:
                current_rows.append(row)

        if current_rows:
            parts.append("\n".join([header_block, *current_rows]))
        return parts
