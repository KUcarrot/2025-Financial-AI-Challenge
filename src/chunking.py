"""금융 법령은 조문 단위로, 그 밖의 문서는 문자 길이에 따라 분할한다."""

import re
from pathlib import Path

from config import Settings

ARTICLE = re.compile(r"(제[0-9]+조(?:의[0-9]+)?\s*\(.+?\))")


def load_chunks(data_dir: Path, settings: Settings) -> list[str]:
    """기록된 파일 순서와 중복을 유지한다. 순서 파일이 없으면 이름순으로 읽는다."""
    folder = data_dir / "knowledge_base"
    files = {path.name: path for path in folder.glob("*.txt") if path.is_file()}
    if not files:
        raise ValueError(f"{folder}에 TXT 문서가 없습니다.")
    order = data_dir / "source_order.txt"
    names = (
        order.read_text(encoding="utf-8-sig").splitlines()
        if order.exists()
        else sorted(files)
    )
    if sorted(names) != sorted(files):
        raise ValueError("source_order.txt와 knowledge_base의 문서 목록이 다릅니다.")

    chunks = []
    for name in names:
        try:
            text = files[name].read_text(encoding="utf-8")
        except UnicodeDecodeError:
            text = files[name].read_text(encoding="cp949")
        chunks.extend(split_document(text, settings))
    if not chunks:
        raise ValueError("검색할 문서 내용이 없습니다.")
    return chunks


def split_document(text: str, settings: Settings) -> list[str]:
    """원본 규칙대로 첫 조문 앞의 머리말을 제외하고 제목과 본문을 묶는다."""
    parts = ARTICLE.split(text)
    if len(parts) > 1:
        return [(title + body).strip() for title, body in zip(parts[1::2], parts[2::2])]

    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap
    )
    return splitter.split_text(text)
