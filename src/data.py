"""대회 입력과 제출 양식을 확인하고 답변을 CSV로 저장한다."""

import csv
import hashlib
import platform
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from config import ROOT


def read_pairs(
    path: Path, column: str, *, template: bool = False
) -> list[tuple[str, str]]:
    """ID와 값 두 열을 순서대로 읽는다. 양식에만 빈 Answer를 허용한다."""
    result = []
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream, strict=True)
        if next(rows, None) != ["ID", column]:
            raise ValueError(f"{path.name} 열은 ID,{column}이어야 합니다.")
        for number, row in enumerate(rows, 2):
            if len(row) != 2 or not row[0].strip() or row[0] in seen:
                raise ValueError(f"{path.name} {number}행의 열 수 또는 ID 오류")
            if not template and not row[1].strip():
                raise ValueError(f"{path.name} {number}행의 빈 {column}")
            seen.add(row[0])
            result.append(tuple(row))
    if not result:
        raise ValueError(f"{path.name} 데이터가 없습니다.")
    return result


def load_questions(path: Path, template: Path | None) -> tuple[list[str], list[str]]:
    """입력과 제출 양식의 ID 순서를 확인한다."""
    rows = read_pairs(path, "Question")
    ids = [key for key, _ in rows]
    if template:
        sample = read_pairs(template, "Answer", template=True)
        if ids != [key for key, _ in sample]:
            raise ValueError("질문과 제출 양식의 ID 또는 순서가 다릅니다.")
    return ids, [question for _, question in rows]


def save_submission(path: Path, ids: list[str], answers: list[str]) -> None:
    """Colab의 UTF-8 BOM과 LF를 유지하고 기존 파일은 덮어쓰지 않는다."""
    if not ids or len(ids) != len(answers) or len(set(ids)) != len(ids):
        raise ValueError("ID 중복 또는 응답 수 오류")
    if any(not value.strip() for value in ids + answers):
        raise ValueError("빈 ID 또는 답변")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["ID", "Answer"])
        writer.writerows(zip(ids, answers))


def input_hashes(folder: Path) -> dict[str, str]:
    """실행을 비교할 수 있도록 로컬 절대 경로 없이 입력 파일을 식별한다."""
    files = [folder / "test.csv", folder / "sample_submission.csv"]
    order = folder / "source_order.txt"
    if order.exists():
        files.append(order)
    files.extend(sorted((folder / "knowledge_base").glob("*.txt")))
    return {
        path.relative_to(folder).as_posix(): hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        for path in files
        if path.is_file()
    }


def runtime_versions() -> dict[str, str]:
    """설치 요구사항과 구분해 현재 실행 환경의 실제 패키지 버전을 기록한다."""
    versions = {"python": platform.python_version()}
    requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    for line in requirements.splitlines():
        if "==" not in line or line.startswith("#"):
            continue
        package = line.split("==", 1)[0]
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = "not installed"
    return versions
