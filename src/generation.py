"""Midm에 전달할 문항별 메시지를 구성하고 제출 답변을 추출한다."""

import json
import random
import re
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from config import Settings

EXAMPLE = (
    "--- 예시 ---\n질문: 개인신용정보의 보유 기간으로 올바르지 않은 것은?\n"
    "선택지:\n1. 금융거래 종료일로부터 5년\n2. 상거래관계 종료일로부터 10년\n답변: 2"
)
DIGITS = {
    **{0xFF10 + i: str(i) for i in range(10)},
    **{0x2460 + i: str(i + 1) for i in range(20)},
}
OPTION = re.compile(r"^([1-9][0-9]?)(?:\s+|[.)]\s*)\S")
ANSWER = re.compile(r"\b([1-9][0-9]?)(?=\b|번|입니다)")


def split_question(text: str) -> tuple[str, list[str]]:
    """연도나 수량과 구분하기 위해 번호 다음에 구분자가 있는 줄을 찾는다."""
    body, options = [], []
    for line in text.strip().split("\n"):
        line = line.strip()
        target = options if OPTION.match(line) else body
        target.append(line)
    return " ".join(body), options


def make_prompt(text: str, context: str, tokenizer: Any) -> str:
    """보존된 Midm 노트북의 문항별 메시지와 줄바꿈을 유지한다."""
    question, options = split_question(text)
    prefix = f"--- 컨텍스트 ---\n{context}\n\n"
    if len(options) >= 2:
        system = (
            "주어진 '컨텍스트'와 '예시'를 참고하여 아래 '질문'에 대한 "
            "정답 선택지 번호만 출력하세요."
        )
        choices = "\n".join(options)
        user = (
            f"{prefix}{EXAMPLE}\n\n--- 실제 문제 ---\n질문: {question}"
            f"\n\n--- 선택지 ---\n{choices}"
        )
    else:
        system = (
            "주어진 컨텍스트를 바탕으로, 단계별 추론 과정을 거쳐 "
            "'질문'에 대한 전문적인 답변을 생성하세요."
        )
        user = f"{prefix}--- 질문 ---\n{text}"
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        tokenize=False,
        add_generation_prompt=True,
    )


def fit_prompt(
    question: str, context: str, tokenizer: Any, budget: int
) -> tuple[str, bool]:
    """입력 한도를 넘을 때에만 문맥의 뒤를 줄이고 질문과 선택지는 보존한다."""
    prompt = make_prompt(question, context, tokenizer)
    if len(tokenizer.encode(prompt, verbose=False)) <= budget:
        return prompt, False

    best = make_prompt(question, "", tokenizer)
    if len(tokenizer.encode(best, verbose=False)) > budget:
        raise ValueError("질문과 선택지만으로도 모델의 입력 한도를 넘습니다.")

    # 토큰 경계에서 한글이 깨지지 않도록 원문을 자른 뒤 전체 메시지를 다시 센다.
    left, right = 0, len(context)
    while left + 1 < right:
        middle = (left + right) // 2
        candidate = make_prompt(question, context[:middle], tokenizer)
        if len(tokenizer.encode(candidate, verbose=False)) <= budget:
            left, best = middle, candidate
        else:
            right = middle
    return best, True


def extract_answer(generated: str, question: str) -> str:
    """숫자와 서식을 정리한다. 번호 파싱 실패 시 기존의 0을 유지한다."""
    if not generated or not generated.strip():
        return "미응답"
    text = generated.strip().translate(DIGITS).replace("**", "")
    text = re.sub(r"#+\s*", "", text)
    text = re.sub(r"^\s*[-\*]\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return "미응답"
    _, options = split_question(question)
    if len(options) >= 2:
        numbers = {OPTION.match(option).group(1) for option in options}
        match = ANSWER.search(text)
        return match.group(1) if match and match.group(1) in numbers else "0"
    return text


def set_seed(seed: int) -> None:
    """임베딩과 생성 모델을 초기화하기 전에 난수 시드를 설정한다."""
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_pipeline(settings: Settings) -> Any:
    """별도의 학습 어댑터 없이 Midm을 4비트 NF4로 로드한다."""
    import torch
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        pipeline,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        settings.language_model,
        revision=settings.language_revision,
        padding_side="left",
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        settings.language_model,
        revision=settings.language_revision,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=settings.double_quantization,
            bnb_4bit_quant_type=settings.quantization_type,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
    )
    return pipeline("text-generation", model=model, tokenizer=tokenizer)


def generate_answers(
    pipe: Any,
    questions: list[str],
    contexts: list[str],
    settings: Settings,
    *,
    ids: list[str] | None = None,
    log_path: Path | None = None,
) -> list[str]:
    """문항 순서대로 생성하고 완료된 배치의 원시 응답을 로컬에 남긴다."""
    if ids is None:
        ids = [str(i) for i in range(len(questions))]
    if len(ids) != len(questions) or len(questions) != len(contexts):
        raise ValueError("문항 ID, 질문 및 검색 문맥의 개수가 다릅니다.")
    limits = [
        getattr(pipe.model.config, "max_position_embeddings", None),
        getattr(pipe.tokenizer, "model_max_length", None),
    ]
    limit = min((n for n in limits if isinstance(n, int) and 0 < n < 10**9), default=0)
    budget = limit - settings.max_new_tokens
    if budget <= 0:
        raise ValueError("모델의 입력 한도와 최대 생성 토큰 수를 확인하세요.")

    answers = []
    log = log_path.open("x", encoding="utf-8") if log_path else nullcontext()
    with log as stream:
        for start in range(0, len(questions), settings.batch_size):
            end = min(start + settings.batch_size, len(questions))
            prompts, shortened = [], []
            for i in range(start, end):
                try:
                    prompt, cut = fit_prompt(
                        questions[i], contexts[i], pipe.tokenizer, budget
                    )
                except ValueError as error:
                    raise ValueError(f"{ids[i]} {error}") from error
                prompts.append(prompt)
                shortened.append(cut)
            outputs = pipe(
                prompts,
                batch_size=settings.batch_size,
                max_new_tokens=settings.max_new_tokens,
                temperature=settings.temperature,
                top_p=settings.top_p,
                return_full_text=False,
            )
            for i, result, cut in zip(
                range(start, end), outputs, shortened, strict=True
            ):
                text = result[0].get("generated_text", "") if result else ""
                answer = extract_answer(text, questions[i])
                answers.append(answer)
                if stream:
                    record = {
                        "id": ids[i],
                        "raw": text,
                        "answer": answer,
                        "context_shortened": cut,
                    }
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            if stream:
                stream.flush()
    return answers
