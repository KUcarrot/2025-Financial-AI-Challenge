# 2025 Financial AI Challenge

**금융보안 질의응답, 예선 42위, 최종 점수 0.64204**

## Overview

금융보안 질문에 답하기 위해 검색 증강 생성(RAG)을 사용했다. 금융 법령과 보안 가이드에서 질문과 관련된 내용을 찾고, 이를 근거로 Midm이 답변을 생성하도록 했다.

대회 문제는 총 515문항이다. 객관식 500문항은 선택지 번호 하나를, 주관식 15문항은 질문에 대한 설명을 제출해야 했다. 두 유형은 같은 문서 검색 과정을 거치고, 프롬프트와 답변 처리 방식은 각각 달리했다.

## Workflow

```mermaid
flowchart TD
    A["금융 법령 및 보안 가이드"] --> B["문서 분할"]
    B --> C["jhgan 문장 임베딩"]
    C --> D["FAISS 인덱스"]
    D --> E["관련 문서 검색"]
    Q["test.csv"] --> E
    E --> F{"문항 유형"}
    F -->|객관식| G["근거 + 질문 + 선택지"]
    F -->|주관식| H["근거 + 질문"]
    G --> I["Midm 답변 생성"]
    H --> I
    I --> J["유형별 답변 후처리"]
    J --> K["submission.csv"]
```

## Methodology

### 1. Document Chunking

법령을 일정한 길이로 자르면 조문 제목과 세부 항목이 서로 다른 구간에 들어갈 수 있다. 이를 피하기 위해 각 조의 제목부터 다음 조가 시작되기 직전까지를 하나의 검색 단위로 묶었다. 조문 형식을 찾을 수 없는 문서는 1,000자 이내로 나누고 인접 구간이 최대 100자까지 겹치도록 했다.

기본 설정은 대회 코드와 같이 괄호 제목이 있는 조문을 찾고 첫 조문 앞의 텍스트를 제외한다. 본문에서 다른 법 조항을 인용하는 부분도 조문 경계로 인식할 수 있다. 첫 조문 앞의 내용도 검색하려면 `--include-preamble`을 사용한다.

### 2. Retrieval

분할한 문서를 jhgan의 한국어 문장 임베딩 모델로 벡터화해 FAISS 인덱스에 저장했다. 질문도 같은 모델로 벡터화한 뒤 유사한 문서를 검색했다. 객관식은 선택지에만 등장하는 용어도 검색에 반영할 수 있도록 질문과 선택지를 함께 입력했다.

### 3. Answer Generation

검색한 문서를 질문과 함께 Midm에 전달했다. 문항 유형에 따라 모델에 요청하는 답변 형식과 제출 전에 처리할 내용을 구분했다.

| 문항 유형 | 프롬프트 구성 | 답변 처리 |
|---|---|---|
| 객관식 | 검색한 근거, 질문, 선택지를 제공하고 정답 번호 하나를 요청했다. | 원문자와 전각 숫자를 일반 숫자로 바꾼 뒤 선택지 번호를 추출했다. |
| 주관식 | 검색한 근거를 바탕으로 질문에 답하도록 요청했다. | 제목과 목록 기호, 불필요한 공백을 정리해 서술형 답변을 구성했다. |

마지막으로 `sample_submission.csv`의 ID 순서에 맞춰 515개 답변을 `ID`와 `Answer` 두 열로 저장했다.

현재 코드는 Midm을 4비트 NF4로 불러오며 별도 학습 어댑터를 사용하지 않는다. 입력과 최대 생성 토큰 수의 합이 모델 한도를 넘으면 검색 문맥의 뒤쪽만 줄인다. 질문과 선택지만으로도 한도를 넘으면 해당 문항 ID를 표시하고 중단한다.

## Repository Structure

```text
2025-Financial-AI-Challenge/
├── main.py
├── config.py
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── chunking.py
│   ├── retrieval.py
│   └── generation.py
├── tests/
│   ├── test_submission.py
│   └── test_inference.py
├── README.md
├── requirements.txt
└── .gitignore
```

`main.py`에서 전체 실행 순서를, `config.py`에서 모델과 검색 설정을 확인할 수 있다. `src/data.py`는 CSV 입출력을 담당한다. `src/chunking.py`, `src/retrieval.py`, `src/generation.py` 순으로 읽으면 문서를 분할하고 관련 조문을 찾아 답변을 만드는 과정을 따라갈 수 있다.

## Installation

Python 3.10 가상환경에서 다음 명령을 실행한다. 전체 추론에는 BF16을 지원하는 NVIDIA GPU와 CUDA용 PyTorch가 필요하다. 처음 실행할 때 Hugging Face에서 모델을 내려받는다.

```bash
python -m pip install -r requirements.txt
```

## Data Preparation

[대회 페이지](https://dacon.io/competitions/official/236527/overview/description)에서 제공한 문제와 제출 양식, 당시 수집한 금융 법령 및 보안 자료의 TXT 원문은 저장소에 포함하지 않았다. 각 자료의 이용 조건에 따라 확보한 파일을 다음과 같이 배치한다. `source_order.txt`는 문서 파일명을 한 줄에 하나씩 기록한 선택 파일이다. 생략하면 파일명 순서로 읽는다.

```text
data/
├── test.csv
├── sample_submission.csv
├── knowledge_base/
│   └── *.txt
└── source_order.txt
```

## Usage

가상 문항으로 테스트하려면 첫 번째 명령을, 준비한 데이터의 ID 순서와 문서 분할 결과를 확인하려면 두 번째 명령을 실행한다. 두 명령 모두 모델을 다운로드하지 않는다.

```bash
python -m unittest discover -s tests -v
python main.py --check
```

전체 추론은 다음 명령으로 실행한다.

```bash
python main.py
```

문서의 내용이나 순서, 임베딩 모델의 이름 또는 버전이 달라지면 `artifacts/faiss_index/`에 새 문서 벡터를 저장한다. 각 실행의 결과는 `results/<run_id>/`에 남긴다.

| 파일 | 기록 내용 |
|---|---|
| `config.json` | 모델 버전, 실제 패키지 버전, 생성 설정, 입력 파일 해시 |
| `answers.jsonl` | 완료된 배치의 문항 ID, 원시 응답, 제출 답변, 문맥 축소 여부 |
| `submission.csv` | 전체 추론이 끝난 뒤 저장하는 제출 파일 |
| `summary.json` | 제출 파일 해시, 미응답과 선택지 번호 추출 실패 문항 ID |

서식을 정리한 뒤 내용이 없으면 `미응답`을 기록한다. 객관식에서 추출한 번호가 실제 선택지에 없거나 번호를 찾지 못하면 `0`을 기록한다. 중간 기록은 로컬에만 남으며 다음 실행에서 자동으로 이어서 생성하지 않는다.

## Validation

2025년 8월 27일 제출 버전을 기준으로 보존된 대회 코드를 재구성했다. 당시 실행 설정이 모두 남아 있지 않아 검색 문서 수는 1개, 생성 한도는 파일명에 표시된 2,048토큰, 추론 배치 크기는 1로 가정했다. 각각 `--top-k`, `--max-new-tokens`, `--batch-size`로 조정할 수 있다. 상단의 점수는 대회 예선 최종 성적이다.

모델은 재구성 시점에 확인한 버전으로 고정했다. 다른 버전으로 실행하려면 `--embedding-revision`과 `--language-revision`을 지정한다. Midm과 토크나이저는 같은 버전을 사용한다.

보존된 TXT 35개를 당시 순서로 읽었을 때 기본 설정에서 문서 조각 4,010개의 본문과 순서가 기존 인덱스 기록과 일치했다. 515문항에 같은 예시 문맥을 넣어 비교한 결과, 연도로 시작하는 질문을 선택지로 읽던 한 문항의 프롬프트만 달라졌다. 저장된 답변을 다시 CSV로 쓴 결과도 원본과 일치했다. 실제 모델의 전체 답변과 대회 점수 재현은 검증하지 못했다.

## References

- [2025 금융 AI Challenge 대회 개요](https://dacon.io/competitions/official/236527/overview/description)
- [예선 평가 기준](https://dacon.io/competitions/official/236527/overview/evaluation)
- [대회 데이터 이용 약관](https://dacon.io/competitions/official/236527/agreement)
- [jhgan/ko-sroberta-multitask](https://huggingface.co/jhgan/ko-sroberta-multitask)
- [K-intelligence/Midm-2.0-Base-Instruct](https://huggingface.co/K-intelligence/Midm-2.0-Base-Instruct)
