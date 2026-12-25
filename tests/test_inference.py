"""가상 문항과 벡터로 문서 검색, 프롬프트 및 정답 추출을 검증한다."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

import main
from config import Settings
from src.chunking import load_chunks, split_document
from src.data import read_pairs
from src.generation import (
    extract_answer,
    fit_prompt,
    generate_answers,
    make_prompt,
    split_question,
)
from src.retrieval import build_index, retrieve_contexts

CHOICE = "휴관일은?\n1. 월요일\n2. 화요일"
SHORT = "대출 절차를 설명하시오."


def mock_pipeline() -> Mock:
    """토큰 하나를 문자 하나로 계산해 모델 없이 길이 제한을 검사한다."""
    pipe = Mock()
    pipe.model.config.max_position_embeddings = 4096
    pipe.tokenizer.model_max_length = 8192
    pipe.tokenizer.apply_chat_template.side_effect = (
        lambda messages, **kwargs: messages[-1]["content"]
    )
    pipe.tokenizer.encode.side_effect = lambda prompt, **kwargs: list(prompt)
    return pipe


class InferenceTests(unittest.TestCase):
    def test_prompt_budget(self):
        tokenizer = mock_pipeline().tokenizer
        full = make_prompt(CHOICE, "근거", tokenizer)
        self.assertEqual(
            fit_prompt(CHOICE, "근거", tokenizer, len(full)), (full, False)
        )
        short, cut = fit_prompt(CHOICE, "근거" * 500, tokenizer, len(full))
        self.assertTrue(cut)
        self.assertEqual(short, full)
        with self.assertRaises(ValueError):
            fit_prompt(CHOICE, "", tokenizer, 1)

    def test_interrupted_generation(self):
        pipe = mock_pipeline()
        pipe.side_effect = [[[{"generated_text": "**"}]], RuntimeError("중단")]
        with tempfile.TemporaryDirectory() as name:
            log = Path(name) / "answers.jsonl"
            with self.assertRaisesRegex(RuntimeError, "중단"):
                generate_answers(
                    pipe,
                    [SHORT, CHOICE],
                    ["가" * 5000, "나"],
                    Settings(),
                    ids=["A", "B"],
                    log_path=log,
                )
            record = json.loads(log.read_text(encoding="utf-8"))
            self.assertEqual(record["id"], "A")
            self.assertEqual(record["raw"], "**")
            self.assertEqual(record["answer"], "미응답")
            self.assertTrue(record["context_shortened"])

    def test_numeric_question_and_answer_formats(self):
        question = "2023년 휴관일은?\n1 월요일\n2 화요일"
        self.assertEqual(split_question(question)[0], "2023년 휴관일은?")
        for output, expected in [
            ("①번", "1"),
            ("정답은 ２번입니다.", "2"),
            ("2입니다.", "2"),
            ("보기 6", "0"),
            ("12번", "0"),
            ("2023년 기준 2번", "2"),
        ]:
            with self.subTest(output=output):
                self.assertEqual(extract_answer(output, question), expected)

    def test_formatting_only(self):
        for text in ("**", "###", "- **", "  "):
            self.assertEqual(extract_answer(text, SHORT), "미응답")

    def test_invalid_embeddings(self):
        encoder = Mock()
        index = Mock(ntotal=2, d=2)
        with tempfile.TemporaryDirectory() as folder:
            for invalid in (
                [[np.nan, 1]],
                [[0, np.inf]],
                [[0, 0]],
                [[1, 0], [1, 0]],
                [1, 2],
            ):
                encoder.encode.return_value = invalid
                with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                    build_index(["a"], encoder, Settings(), Path(folder))
                with self.assertRaises(ValueError):
                    retrieve_contexts(["q"], ["a", "b"], encoder, index, 1)
            self.assertEqual(list(Path(folder).iterdir()), [])
            index.search.assert_not_called()

    def test_invalid_search_results(self):
        encoder = Mock()
        encoder.encode.return_value = [[0, 1]]
        index = Mock(ntotal=2, d=2)
        for position in (-1, 2):
            index.search.return_value = (np.array([[1.0]]), np.array([[position]]))
            with self.assertRaises(ValueError):
                retrieve_contexts(["q"], ["a", "b"], encoder, index, 1)

    def test_submission_pipeline(self):
        """두 모델만 대체해 실제 FAISS 검색과 실행 폴더 생성을 검증한다."""
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            folder = root / "knowledge_base"
            folder.mkdir()
            (folder / "rules.txt").write_text(
                "제1조(휴관) 화요일\n제2조(대출) 신청서", encoding="utf-8"
            )
            (root / "test.csv").write_text(
                f'ID,Question\nA,"{CHOICE}"\nB,{SHORT}\n', encoding="utf-8"
            )
            (root / "sample_submission.csv").write_text(
                "ID,Answer\nA,0\nB,0\n", encoding="utf-8"
            )
            models = Mock()
            models.SentenceTransformer.return_value.encode.return_value = [
                [1, 0],
                [0, 1],
            ]
            pipe = mock_pipeline()
            pipe.side_effect = [
                [[{"generated_text": "②"}]],
                [[{"generated_text": "신청서"}]],
            ]
            with (
                patch.dict(
                    sys.modules, {"torch": Mock(), "sentence_transformers": models}
                ),
                patch.object(sys, "argv", ["main.py", "--data-dir", name]),
                patch.object(main, "RESULTS", root / "results"),
                patch.object(main, "INDEX", root / "index"),
                patch.object(main.generation, "set_seed"),
                patch.object(main.generation, "load_pipeline", return_value=pipe),
            ):
                main.main()
            (run,) = (root / "results").iterdir()
            self.assertEqual(
                read_pairs(run / "submission.csv", "Answer"),
                [("A", "2"), ("B", "신청서")],
            )
            metadata = json.loads((run / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["rows"], 2)
            self.assertEqual(metadata["top_k"], 1)

    def test_articles(self):
        text = "머리말\n제1조(목적)\n본문\n제2조의2 (휴관일)\n화요일"
        self.assertEqual(
            split_document(text, Settings()),
            ["제1조(목적)\n본문", "제2조의2 (휴관일)\n화요일"],
        )
        self.assertEqual(
            split_document(text, Settings(include_preamble=True)),
            ["머리말", *split_document(text, Settings())],
        )

    def test_fallback_overlap(self):
        settings = Settings(chunk_size=5, chunk_overlap=2)
        self.assertEqual(split_document("abcdefgh", settings), ["abcde", "defgh"])

    def test_source_order(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            folder = root / "knowledge_base"
            folder.mkdir()
            for label in ("a", "b"):
                (folder / f"{label}.txt").write_text(
                    f"제1조(제목){label}", encoding="cp949"
                )
            order = root / "source_order.txt"
            order.write_text("b.txt\na.txt\n", encoding="utf-8")
            self.assertEqual(
                load_chunks(root, Settings()), ["제1조(제목)b", "제1조(제목)a"]
            )
            order.write_text("b.txt\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_chunks(root, Settings())

    def test_search_and_cache(self):
        encoder = Mock()
        encoder.encode.return_value = [[1, 0], [0, 1]]
        chunks = ["대출", "휴관"]
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            _, key = build_index(chunks, encoder, Settings(), folder)
            index, cached = build_index(chunks, encoder, Settings(), folder)
            self.assertEqual(key, cached)
            encoder.encode.assert_called_once()
            encoder.encode.return_value = [[0, 1], [1, 0]]
            contexts = retrieve_contexts([CHOICE, SHORT], chunks, encoder, index, 3)
            self.assertEqual(contexts, ["휴관\n\n대출", "대출\n\n휴관"])
            self.assertEqual(
                encoder.encode.call_args.args[0][0], CHOICE.replace("\n", " ")
            )
            _, updated = build_index(chunks[::-1], encoder, Settings(), folder)
            self.assertNotEqual(key, updated)

    def test_prompt(self):
        tokenizer = Mock()
        for question in (CHOICE, SHORT):
            make_prompt(question, "검색 근거", tokenizer)
            system, user = tokenizer.apply_chat_template.call_args.args[0]
            self.assertEqual(system["role"], "system")
            self.assertIn("검색 근거", user["content"])
            self.assertEqual("--- 선택지 ---" in user["content"], question == CHOICE)

    def test_generation(self):
        pipe = mock_pipeline()
        pipe.return_value = [
            [{"generated_text": "**②**"}],
            [{"generated_text": "# 절차\n- 신청"}],
        ]
        answers = generate_answers(
            pipe, [CHOICE, SHORT], ["가", "나"], Settings(batch_size=2)
        )
        self.assertEqual(answers, ["2", "절차 신청"])
        self.assertEqual(pipe.call_args.kwargs["max_new_tokens"], 2048)
        self.assertFalse(pipe.call_args.kwargs["return_full_text"])
        self.assertEqual(extract_answer("답은 １.", CHOICE), "1")
        self.assertEqual(extract_answer("모름", CHOICE), "0")
        self.assertEqual(extract_answer("", SHORT), "미응답")
