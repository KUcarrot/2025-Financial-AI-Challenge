"""대회 데이터 없이 CSV 입출력과 ID 보존을 검사한다."""

import tempfile
import unittest
from pathlib import Path

from src.data import load_questions, read_pairs, save_submission


class SubmissionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        self.test = self.folder / "test.csv"
        self.sample = self.folder / "sample_submission.csv"
        self.test.write_text(
            'ID,Question\nB,"문항\n1. 가\n2. 나"\nA,설명\n',
            encoding="utf-8",
            newline="",
        )
        self.sample.write_text("ID,Answer\nB,0\nA,0\n", encoding="utf-8-sig")

    def test_csv_round_trip(self):
        ids, questions = load_questions(self.test, self.sample)
        self.assertEqual(ids, ["B", "A"])
        self.assertEqual(questions[0], "문항\n1. 가\n2. 나")
        target = self.folder / "submission.csv"
        answers = ["2", "쉼표, 포함"]
        save_submission(target, ids, answers)
        self.assertEqual(
            target.read_bytes(), 'ID,Answer\nB,2\nA,"쉼표, 포함"\n'.encode("utf-8-sig")
        )
        self.assertEqual(read_pairs(target, "Answer"), list(zip(ids, answers)))
        with self.assertRaises(FileExistsError):
            save_submission(target, ids, answers)

    def test_wrong_id_order(self):
        self.sample.write_text("ID,Answer\nA,0\nB,0\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            load_questions(self.test, self.sample)

    def test_invalid_questions(self):
        for rows in ("B,첫째\nB,둘째", "A, ", ",질문", "A,열,추가", ""):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.test.write_text("ID,Question\n" + rows, encoding="utf-8")
                load_questions(self.test, None)

    def test_invalid_answers(self):
        for ids, answers in [(["A"], []), (["A"], [" "]), (["A", "A"], ["1", "2"])]:
            with self.subTest(answers=answers), self.assertRaises(ValueError):
                save_submission(self.folder / "out.csv", ids, answers)
