"""금융보안 문항을 읽고 관련 조문을 검색해 대회 제출 파일을 만든다."""

import argparse
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from config import DATA, INDEX, RESULTS, Settings
from src import data, generation, retrieval
from src.chunking import load_chunks


def main() -> None:
    """입력만 검사하거나 문서 검색부터 답변 저장까지 실행한다."""
    # 1. Configuration
    defaults = Settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="모델 없이 입력만 검사")
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument(
        "--include-preamble",
        action="store_true",
        default=defaults.include_preamble,
        help="첫 조문 앞의 텍스트도 검색 범위에 포함",
    )
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--top-k", type=int, default=defaults.top_k)
    parser.add_argument("--max-new-tokens", type=int, default=defaults.max_new_tokens)
    args = parser.parse_args()
    if min(args.batch_size, args.top_k, args.max_new_tokens) < 1:
        parser.error("배치 크기, 검색 개수와 생성 한도는 양수여야 합니다.")
    settings = Settings(
        batch_size=args.batch_size,
        top_k=args.top_k,
        max_new_tokens=args.max_new_tokens,
        include_preamble=args.include_preamble,
    )

    # 2. Data Loading
    ids, questions = data.load_questions(
        args.data_dir / "test.csv", args.data_dir / "sample_submission.csv"
    )
    chunks = load_chunks(args.data_dir, settings)
    multiple = sum(len(generation.split_question(q)[1]) >= 2 for q in questions)
    print(
        f"객관식 {multiple}개, 주관식 {len(ids) - multiple}개, "
        f"문서 조각 {len(chunks)}개"
    )
    if args.check:
        return

    # 3. Index Preparation
    import torch
    from sentence_transformers import SentenceTransformer

    generation.set_seed(settings.seed)
    encoder = SentenceTransformer(settings.embedding_model, device="cuda")
    index, key = retrieval.build_index(chunks, encoder, settings, INDEX)

    # 4. Retrieval
    contexts = retrieval.retrieve_contexts(
        questions, chunks, encoder, index, settings.top_k
    )
    del encoder, index
    torch.cuda.empty_cache()

    # 5. Answer Generation
    pipe = generation.load_pipeline(settings)
    run = RESULTS / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run.mkdir(parents=True, exist_ok=False)
    metadata = {**asdict(settings), "index_key": key, "rows": len(ids)}
    (run / "config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    answers = generation.generate_answers(
        pipe, questions, contexts, settings, ids=ids, log_path=run / "answers.jsonl"
    )

    # 6. Export
    data.save_submission(run / "submission.csv", ids, answers)
    print(f"저장 완료 {run / 'submission.csv'}")


if __name__ == "__main__":
    main()
