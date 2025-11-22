"""
QueryLibrary 생성 스크립트: RAG 시스템의 전처리 단계
====================================================

이 스크립트는 RAG 시스템 사용 전 **반드시 먼저 실행**해야 하는 전처리 단계입니다.

목적:
-----
1. 레이블된 질문-SQL 쌍 데이터셋을 로드
2. 모든 질문을 Sentence Embeddings으로 변환
3. 임베딩을 pickle 파일로 저장 (빠른 로드를 위해)
4. 이후 RAG 시스템에서 즉시 사용 가능

왜 사전 계산이 필요한가?:
-----------------------
**실시간 임베딩의 문제점**:
- Sentence Transformer 모델 로드: 5~10초
- 각 질문 임베딩 계산: 0.1~1초
- 100개 질문이면 10~100초 소요
- 매번 사용자가 기다려야 함

**사전 계산의 장점**:
- 한 번만 계산 (오프라인)
- pickle로 저장: 로드 시간 < 1초
- 런타임 성능 향상: 즉시 검색 가능
- 프로덕션 환경에 필수

데이터 흐름:
-----------
Input: text2sql_epi_dataset_omop.xlsx
  ↓ (레이블된 질문-SQL 쌍 읽기)
  ↓
QueryLibrary 생성
  ↓ (BAAI/bge-large-en-v1.5로 임베딩 계산)
  ↓
Output: querylib.pkl
  ↓ (임베딩 + 메타데이터 저장)
  ↓
RAG 시스템에서 로드하여 사용

실행 방법:
----------
```bash
cd scripts
python run_querylib_calc.py
```

출력:
-----
- data_out/querylib.pkl: 임베딩과 데이터가 포함된 pickle 파일
- 크기: 수십~수백 MB (임베딩 차원에 따라)

주의사항:
--------
- 데이터셋 업데이트 시 반드시 재실행 필요
- 임베딩 모델 변경 시 반드시 재실행 필요
- GPU 사용 시 더 빠름 (하지만 CPU로도 충분)
"""

import sys
from dotenv import load_dotenv
import os
import argparse

if __name__ == "__main__":
    # 경로 설정: 프로젝트 루트 디렉토리
    main_path = os.path.join(os.path.dirname(os.getcwd()))
    src_folder = os.path.join(main_path, "text2sql_epi")
    sys.path.append(main_path)
    sys.path.append(src_folder)

    from text2sql_epi.query_library import QueryLibrary

    # 환경 변수 로드 (.env.local)
    load_dotenv("../.env.local")

    # 입출력 폴더 경로
    in_folder = os.path.join(main_path, "dataset")
    out_folder = os.path.join(main_path, "data_out")

    # 명령줄 인자 파서
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_path",
        default=in_folder,
        help="path where the data is stored",
        type=str,
    )
    parser.add_argument(
        "--output_path",
        default=out_folder,
        help="path where the query lib will be generated",
        type=str,
    )
    args = parser.parse_args()

    # 파일 경로 설정
    # 입력: 레이블된 질문-SQL 쌍 (Excel 파일)
    querylib_source_file = os.path.join(in_folder, "text2sql_epi_dataset_omop.xlsx")
    # 출력: 임베딩이 포함된 pickle 파일
    querylib_file = os.path.join(out_folder, "querylib.pkl")

    # 1단계: QueryLibrary 객체 생성 및 데이터 로드
    # ================================================
    # Excel 파일을 읽어서 QueryLibrary 초기화
    # 컬럼 매핑:
    # - QUESTION: 원본 질문
    # - QUESTION_MASKED: 엔티티가 마스킹된 질문 (예: CONDITION, DRUG)
    # - QUERY_SNOWFLAKE_WITH_PLACEHOLDERS: [entity@name] 형식의 SQL 템플릿
    # - QUERY_SNOWFLAKE_RUNNABLE: 실행 가능한 완성된 SQL
    querylib = QueryLibrary(
        querylib_name="patient_counts",
        source="text2sql_epi_dataset_omop",
        querylib_source_file=querylib_source_file,
        col_question="QUESTION",
        col_question_masked="QUESTION_MASKED",
        col_query_w_placeholders="QUERY_SNOWFLAKE_WITH_PLACEHOLDERS",
        col_query_executable="QUERY_SNOWFLAKE_RUNNABLE",
    )

    # 2단계: 임베딩 계산 (가장 시간이 오래 걸리는 단계)
    # ================================================
    print(f"Calculating query library from {querylib_source_file}...")

    # calc_embedding() 함수가 하는 일:
    # 1. BAAI/bge-large-en-v1.5 모델 로드 (HuggingFace에서 자동 다운로드)
    # 2. 각 질문(QUESTION_MASKED)을 1024차원 벡터로 변환
    # 3. 모든 벡터를 numpy 배열로 저장
    # 4. normalize_embeddings=True: 벡터 정규화 (코사인 유사도 최적화)
    #
    # 시간 복잡도: O(n × d)
    # - n: 질문 개수
    # - d: 임베딩 차원 (1024)
    # 예상 시간: 100개 질문 기준 약 30초~2분 (CPU), 10~30초 (GPU)
    querylib.calc_embedding(embedding_model_name="BAAI/bge-large-en-v1.5")

    # 3단계: pickle 파일로 저장
    # ================================================
    # QueryLibrary 객체 전체를 직렬화하여 저장:
    # - DataFrame (질문-SQL 쌍)
    # - 임베딩 행렬 (numpy array)
    # - 메타데이터 (컬럼명, 모델명 등)
    #
    # Pickle 파일의 장점:
    # - 빠른 로드 (1초 미만)
    # - Python 객체 그대로 저장/복원
    # - 임베딩 재계산 불필요
    querylib.save(querylib_file=querylib_file)
    print(f"Embedding calculated and saved to {querylib_file}")

    # 4단계: 검증 - 저장된 파일 로드 테스트
    # ================================================
    print(f"Loading embedding from {querylib_file}")
    querylib = querylib.load(querylib_file=querylib_file)
    print(f"Query library length: {len(querylib)}")
    print("Done")

    # 이제 prediction_pipeline.py에서 이 파일을 로드하여 사용 가능!
    # RAG 시스템은 이 임베딩을 사용하여 유사 질문을 빠르게 검색합니다.
