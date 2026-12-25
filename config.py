"""8월 27일 제출 기록을 기준으로 재구성한 실행 설정."""

import re
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
INDEX = ROOT / "artifacts" / "faiss_index"
RESULTS = ROOT / "results"


@dataclass(frozen=True)
class Settings:
    """보존된 대회 코드에 근거한 기본값이며 당시의 전체 실행 기록은 없다."""

    embedding_model: str = "jhgan/ko-sroberta-multitask"
    # 재구성 시점에 확인한 버전이며 2025년 실행 당시의 커밋은 미상이다.
    embedding_revision: str = "8fca7c9c98c26599be0e14b9916b11a756a26f19"
    embedding_batch_size: int = 32
    language_model: str = "K-intelligence/Midm-2.0-Base-Instruct"
    language_revision: str = "35479c5fc9a18a5db7cc6dbadcf1db68db7beab0"
    quantization_type: str = "nf4"
    double_quantization: bool = True
    chunk_size: int = 1000
    chunk_overlap: int = 100
    include_preamble: bool = False
    top_k: int = 1
    # 제출 파일명의 2048을 생성 한도로 해석한 값이다.
    max_new_tokens: int = 2048
    batch_size: int = 1
    temperature: float = 0.1
    top_p: float = 0.9
    seed: int = 42


def resolve_revision(model: str, revision: str) -> str:
    """모델 로드 전에 Hugging Face 캐시의 실제 커밋을 확인한다."""
    if re.fullmatch(r"[0-9a-f]{40}", revision):
        return revision

    from huggingface_hub import hf_hub_download

    # 심볼릭 링크의 대상이 아닌 snapshots/<commit>/config.json 경로가 필요하다.
    path = hf_hub_download(model, "config.json", revision=revision)
    commit = Path(path).parent.name
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError(f"{model}의 버전을 확인할 수 없습니다.")
    return commit
