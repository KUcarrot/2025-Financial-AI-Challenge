"""문서 벡터를 로컬에 보관하고 FAISS로 관련 조문을 검색한다."""

import hashlib
import json
from pathlib import Path
from typing import Any

from config import Settings


def build_index(
    chunks: list[str], encoder: Any, settings: Settings, directory: Path
) -> tuple[Any, str]:
    """본문과 순서, 모델이 같으면 벡터를 재사용하고 L2 인덱스를 구성한다."""
    import faiss
    import numpy as np

    identity = json.dumps([settings.embedding_model, chunks], ensure_ascii=False)
    key = hashlib.sha256(identity.encode("utf-8")).hexdigest()
    cache = directory / f"{key}.npy"
    if cache.exists():
        vectors = np.load(cache, allow_pickle=False)
    else:
        vectors = encode(encoder, chunks)
        directory.mkdir(parents=True, exist_ok=True)
        temporary = cache.with_suffix(".tmp")
        with temporary.open("wb") as stream:
            np.save(stream, vectors, allow_pickle=False)
        temporary.replace(cache)
    if (
        vectors.ndim != 2
        or len(vectors) != len(chunks)
        or not np.isfinite(vectors).all()
    ):
        raise ValueError(f"문서 벡터 파일을 확인하세요. {cache}")
    index = faiss.IndexFlatL2(vectors.shape[1])
    index.add(vectors)
    return index, key


def retrieve_contexts(
    questions: list[str], chunks: list[str], encoder: Any, index: Any, top_k: int
) -> list[str]:
    """선택지를 포함한 질문으로 검색하고 순위대로 문서 본문을 연결한다."""
    if not chunks or top_k < 1 or index.ntotal != len(chunks):
        raise ValueError("검색 개수 또는 인덱스의 문서 수를 확인하세요.")
    queries = encode(encoder, questions)
    if queries.shape[1] != index.d:
        raise ValueError("질문과 문서의 임베딩 차원이 다릅니다.")
    _, positions = index.search(queries, min(top_k, len(chunks)))
    return ["\n\n".join(chunks[i] for i in row) for row in positions]


def encode(encoder: Any, texts: list[str]) -> Any:
    """대회 때 사용한 임베딩 래퍼처럼 줄바꿈을 공백으로 바꾸고 정규화한다."""
    import numpy as np

    vectors = encoder.encode(
        [text.replace("\n", " ") for text in texts],
        normalize_embeddings=True,
        convert_to_numpy=True,
        batch_size=32,
    )
    return np.ascontiguousarray(vectors, dtype=np.float32)
