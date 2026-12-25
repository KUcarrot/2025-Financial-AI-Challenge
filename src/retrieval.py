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

    identity = json.dumps(
        [settings.embedding_model, settings.embedding_revision, chunks],
        ensure_ascii=False,
    )
    key = hashlib.sha256(identity.encode("utf-8")).hexdigest()
    cache = directory / f"{key}.npy"
    cached = cache.exists()
    if cached:
        vectors = np.load(cache, allow_pickle=False)
    else:
        vectors = encode(encoder, chunks, settings.embedding_batch_size)
    validate_vectors(vectors, len(chunks))
    if not cached:
        directory.mkdir(parents=True, exist_ok=True)
        temporary = cache.with_suffix(".tmp")
        with temporary.open("wb") as stream:
            np.save(stream, vectors, allow_pickle=False)
        temporary.replace(cache)
    index = faiss.IndexFlatL2(vectors.shape[1])
    index.add(vectors)
    return index, key


def retrieve_contexts(
    questions: list[str],
    chunks: list[str],
    encoder: Any,
    index: Any,
    top_k: int,
    *,
    batch_size: int = Settings().embedding_batch_size,
) -> list[str]:
    """선택지를 포함한 질문으로 검색하고 순위대로 문서 본문을 연결한다."""
    import numpy as np

    if not questions or not chunks or top_k < 1 or index.ntotal != len(chunks):
        raise ValueError("검색 개수 또는 인덱스의 문서 수를 확인하세요.")
    queries = encode(encoder, questions, batch_size)
    validate_vectors(queries, len(questions))
    if queries.shape[1] != index.d:
        raise ValueError("질문과 문서의 임베딩 차원이 다릅니다.")
    count = min(top_k, len(chunks))
    distances, positions = index.search(queries, count)
    # FAISS의 검색 실패 표시인 -1을 Python의 마지막 원소로 해석하지 않는다.
    if (
        positions.shape != (len(questions), count)
        or not np.isfinite(distances).all()
        or (positions < 0).any()
        or (positions >= len(chunks)).any()
    ):
        raise ValueError("FAISS 검색 결과의 거리 또는 문서 번호가 유효하지 않습니다.")
    return ["\n\n".join(chunks[i] for i in row) for row in positions]


def encode(encoder: Any, texts: list[str], batch_size: int) -> Any:
    """대회 때 사용한 임베딩 래퍼처럼 줄바꿈을 공백으로 바꾸고 정규화한다."""
    import numpy as np

    vectors = encoder.encode(
        [text.replace("\n", " ") for text in texts],
        normalize_embeddings=True,
        convert_to_numpy=True,
        batch_size=batch_size,
    )
    return np.ascontiguousarray(vectors, dtype=np.float32)


def validate_vectors(vectors: Any, rows: int) -> None:
    """문서 캐시와 검색 입력에서 비정상 행을 미리 차단한다."""
    import numpy as np

    if (
        vectors.ndim != 2
        or rows < 1
        or vectors.shape[0] != rows
        or not np.isfinite(vectors).all()
        or not vectors.any(axis=1).all()
    ):
        raise ValueError("임베딩의 행 수, 차원과 벡터 값을 확인하세요.")
