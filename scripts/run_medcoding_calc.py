"""
의료 코딩 온톨로지 생성 스크립트: 플레이스홀더 치환을 위한 전처리
====================================================================

이 스크립트는 SQL 플레이스홀더를 실제 의료 코드로 치환하기 위한 전처리 단계입니다.

목적:
-----
1. 의료 온톨로지 (SNOMED, RxNorm, CPT4) 로드
2. 모든 의료 용어를 Sentence Embeddings으로 변환
3. 임베딩을 pickle 파일로 저장
4. 런타임 시 빠른 코드 매핑 가능

run_querylib_calc.py와의 차이:
------------------------------
| 항목          | run_querylib_calc.py      | run_medcoding_calc.py        |
|---------------|---------------------------|------------------------------|
| 목적          | 질문-SQL 쌍 임베딩        | 의료 용어-코드 임베딩        |
| 입력 데이터   | text2sql_epi_dataset.xlsx | medcodes_mockup.xlsx         |
| 클래스        | QueryLibrary              | MedCodingOnto                |
| 출력          | querylib.pkl              | medcodes_onto.pkl            |
| 사용 시점     | RAG 검색 (항상)           | 의료 코딩 (선택사항)         |

왜 필요한가?:
------------
**문제**: LLM이 생성한 SQL에 플레이스홀더 포함
- 예: `WHERE condition_concept_id IN ([condition@diabetes])`
- OMOP-CDM은 표준 코드 필요: `WHERE condition_concept_id IN (201826, 443238)`

**해결**: 의료 온톨로지 검색
1. "diabetes" 추출
2. 임베딩으로 변환
3. 코사인 유사도로 SNOMED 검색
4. 가장 유사한 코드 반환: 201826 (Type 2 diabetes), 443238 (Type 1 diabetes)

의료 코드 체계:
--------------
- **SNOMED CT**: 질환/증상 (Systematized Nomenclature of Medicine)
  예: diabetes mellitus → 201826
- **RxNorm**: 약물 (미국 NLM 표준)
  예: metformin → 860975
- **CPT4**: 시술 (Current Procedural Terminology)
  예: blood glucose test → 82947

데이터 흐름:
-----------
Input: medcodes_mockup.xlsx
  ↓ (의료 용어-코드 쌍 읽기)
  ↓  예: diabetes mellitus | 201826 | SNOMED
  ↓
MedCodingOnto 생성
  ↓ (BAAI/bge-large-en-v1.5로 임베딩 계산)
  ↓
Output: medcodes_onto.pkl
  ↓ (용어 임베딩 + 코드 매핑 저장)
  ↓
sql_post_processor에서 로드하여 플레이스홀더 치환

실행 방법:
----------
```bash
cd scripts
python run_medcoding_calc.py
```

출력:
-----
- data_out/medcodes_onto.pkl: 의료 용어 임베딩 + 코드 매핑
- 크기: 의료 온톨로지 규모에 따라 (목업: 수 MB, 전체: 수 GB)

주의사항:
--------
**이 스크립트는 목업(mockup) 데이터 사용**:
- medcodes_mockup.xlsx: 데모용 소규모 데이터
- 실제 프로덕션에서는:
  1. 전체 SNOMED-CT 온톨로지 사용 (국립의학도서관)
  2. 또는 Qdrant 같은 벡터 DB 사용 (수십만 개 코드)
  3. 현재 목업으로는 정확한 코드 매핑 불가능

**선택사항**:
- --med_coding=False로 실행 시 불필요
- RAG만 사용하고 코드 치환 생략 가능
- 데모/연구용으로 충분
"""

import sys
from dotenv import load_dotenv
import os
import argparse
import asyncio

if __name__ == "__main__":
    # 경로 설정: 프로젝트 루트 디렉토리
    main_path = os.path.join(os.path.dirname(os.getcwd()))
    src_folder = os.path.join(main_path, "text2sql_epi")
    sys.path.append(main_path)
    sys.path.append(src_folder)

    from text2sql_epi.query_library import MedCodingOnto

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
    # 입력: 의료 온톨로지 (Excel 파일)
    # 구조: CONCEPT_NAME | CONCEPT_ID | VOCABULARY_ID | DOMAIN_ID
    medcodeonto_source_file = os.path.join(in_folder, "medcodes_mockup.xlsx")
    # 출력: 임베딩이 포함된 pickle 파일
    medcodeonto_file = os.path.join(out_folder, "medcodes_onto.pkl")

    # 1단계: MedCodingOnto 객체 생성 및 데이터 로드
    # ================================================
    # Excel 파일을 읽어서 MedCodingOnto 초기화
    # QueryLibrary의 서브클래스이지만 SQL 관련 컬럼 없음
    # col_text="CONCEPT_NAME": 의료 용어명만 임베딩
    #
    # 예시 데이터:
    # CONCEPT_NAME              | CONCEPT_ID | VOCABULARY_ID
    # diabetes mellitus         | 201826     | SNOMED
    # type 2 diabetes           | 443238     | SNOMED
    # metformin                 | 860975     | RxNorm
    medcodeonto = MedCodingOnto(
        ontolib_name="medcodes_mockup",
        source="medcodes_mockup",
        ontolib_source_file=medcodeonto_source_file,
        col_text="CONCEPT_NAME"  # 의료 용어명 컬럼
    )

    # 2단계: 임베딩 계산 (의료 용어 벡터화)
    # ================================================
    print(f"Calculating ontology embeddings from {medcodeonto_source_file}...")

    # calc_embedding() 함수가 하는 일:
    # 1. BAAI/bge-large-en-v1.5 모델 로드
    # 2. 각 의료 용어를 1024차원 벡터로 변환
    #    - "diabetes mellitus" → [0.23, -0.45, ..., 0.12]
    #    - "type 2 diabetes" → [0.21, -0.43, ..., 0.15] (유사한 벡터)
    # 3. 벡터 정규화 (코사인 유사도 최적화)
    #
    # 의미적 유사성 캡처:
    # - "diabetes" ≈ "DM" ≈ "당뇨병" (다른 표현, 같은 의미)
    # - "heart attack" ≈ "myocardial infarction" (일반명 ≈ 의학명)
    medcodeonto.calc_embedding(embedding_model_name="BAAI/bge-large-en-v1.5")

    # 3단계: pickle 파일로 저장
    # ================================================
    # MedCodingOnto 객체 전체를 직렬화:
    # - DataFrame (용어명-코드 매핑)
    # - 임베딩 행렬 (모든 용어의 벡터)
    # - 메타데이터 (어휘 체계 정보)
    medcodeonto.save(querylib_file=medcodeonto_file)
    print(f"Embedding calculated and saved to {medcodeonto_file}")

    # 4단계: 검증 - 저장된 파일 로드 테스트
    # ================================================
    print(f"Loading embedding from {medcodeonto_file}")
    medcodeonto = medcodeonto.load(querylib_file=medcodeonto_file)
    print(f"Ontology length: {len(medcodeonto)}")
    print("Done")

    # 5단계: 실제 검색 테스트 - "atopic dermatitis" 검색
    # ================================================
    # 실전 시나리오:
    # - SQL: WHERE condition_concept_id IN ([condition@atopic dermatitis])
    # - 플레이스홀더 발견: "atopic dermatitis"
    # - 임베딩 검색 → 유사 SNOMED 코드 반환
    #
    # get_similar_codes_from_onto() 작동:
    # 1. "atopic dermatitis" → 임베딩 변환
    # 2. 온톨로지의 모든 용어와 코사인 유사도 계산
    # 3. top_k_screening=10: 상위 10개 후보
    # 4. top_k_prompt=4: 최종 4개 코드 반환
    print("\n=== Test: Searching for 'atopic dermatitis' ===")
    df = asyncio.run(medcodeonto.get_similar_codes_from_onto(
        question_masked="atopic dermatitis",
        top_k_screening=10,  # 1차 후보 10개
        top_k_prompt=4,      # 최종 반환 4개
        sim_threshold=0.0    # 유사도 제한 없음
    ))

    print("\nRetrieved SNOMED codes:")
    print(df)
    # 예상 출력:
    # CONCEPT_NAME                | CONCEPT_ID | Score
    # Atopic dermatitis           | 24079001   | 0.95
    # Atopic eczema              | 43116000   | 0.92
    # Allergic dermatitis        | ...        | 0.85
    # ...

    print("\n이제 prediction_pipeline.py에서 --med_coding=True로 실행하면")
    print("플레이스홀더가 실제 SNOMED 코드로 자동 치환됩니다!")
    print("예: [condition@atopic dermatitis] → 24079001,43116000,...")