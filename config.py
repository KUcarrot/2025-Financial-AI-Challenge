"""8월 27일 제출 기록을 기준으로 재구성한 실행 설정."""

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
    language_model: str = "K-intelligence/Midm-2.0-Base-Instruct"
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
