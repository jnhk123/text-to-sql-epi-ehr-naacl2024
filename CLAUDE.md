# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview
<!-- 프로젝트 개요: 전자건강기록(EHR) 데이터를 사용한 역학 질의응답을 위한 검색 증강 text-to-SQL 생성 시스템 -->

This is a research project implementing retrieval-augmented text-to-SQL generation for epidemiological question answering using electronic health records (EHR). The system converts natural language questions about patient data into SQL queries compatible with the OMOP Common Data Model (OMOP-CDM).
<!-- 자연어 질문을 OMOP-CDM 호환 SQL 쿼리로 변환하는 시스템. 환자 데이터에 대한 자연어 질문을 받아 SQL로 생성 -->

**Paper**: "Retrieval augmented text-to-SQL generation for epidemiological question answering using electronic health records" (NAACL 2024 Clinical NLP Workshop)
- ArXiv: https://arxiv.org/abs/2403.09226

## Essential Commands
<!-- 필수 명령어 -->

### Setup
<!-- 설치 및 환경 설정 -->
```bash
# Installation (Python 3.11)
# Python 3.11 권장
pip install -r requirements.txt

# Environment configuration
# 환경 설정: example.env.local을 복사하여 .env.local 생성 후 자격증명 정보 입력
cp example.env.local .env.local
# Edit .env.local with your credentials (Snowflake, OpenAI/Azure, etc.)
```

### Query Library Compilation (Required First Step)
<!-- 쿼리 라이브러리 컴파일 (필수 첫 단계): RAG를 위한 임베딩 생성 -->
```bash
cd scripts
python run_querylib_calc.py
```
This creates `data_out/querylib.pkl` from the labeled dataset, which is required for RAG.
<!-- 레이블된 데이터셋으로부터 querylib.pkl 생성 (RAG에 필수) -->

### SQL Query Generation
<!-- SQL 쿼리 생성 -->
```bash
cd scripts
# Basic query generation
# 기본 쿼리 생성 (플레이스홀더 포함)
python prediction_pipeline.py --question "How many women with atopic dermatitis?"

# With medical coding (requires medcodes compilation)
# 의료 코딩 포함 (의료 코드 컴파일 필요, SNOMED 개념 ID로 플레이스홀더 치환)
python prediction_pipeline.py --med_coding True --question "How many females with atopic dermatitis"

# With Snowflake database execution
# Snowflake 데이터베이스에서 실제 실행
python prediction_pipeline.py --use_db True --question "Your question here"
```

### Optional: Medical Coding Setup
<!-- 선택사항: 의료 코딩 설정 (SNOMED 개념 매핑용) -->
```bash
cd scripts
python run_medcoding_calc.py
```
Creates `data_out/medcodes_onto.pkl` from the mockup medical ontology for SNOMED concept mapping.
<!-- 목업 의료 온톨로지로부터 medcodes_onto.pkl 생성 (SNOMED 개념 매핑용) -->

## Architecture
<!-- 아키텍처 -->

### Core Pipeline Flow
<!-- 핵심 파이프라인 흐름: 5단계 프로세스 -->
1. **Question Masking**: User question → entity masking (condition/drug/procedure/measurement)
   <!-- 질문 마스킹: 사용자 질문에서 의료 엔티티(질환/약물/시술/측정) 추출 및 마스킹 -->
2. **RAG Retrieval**: Masked question → retrieve similar Q&A pairs from query library (embeddings-based)
   <!-- RAG 검색: 마스킹된 질문으로 임베딩 기반 유사 질문-SQL 쌍 검색 -->
3. **SQL Generation**: LLM generates SQL template with placeholders like `[condition@atopic dermatitis]`
   <!-- SQL 생성: LLM이 플레이스홀더([엔티티타입@이름]) 포함 SQL 템플릿 생성 -->
4. **Medical Coding** (optional): Placeholders → SNOMED/CPT4/RxNorm concept IDs via embedding similarity
   <!-- 의료 코딩 (선택): 플레이스홀더를 임베딩 유사도로 SNOMED/CPT4/RxNorm 개념 ID로 치환 -->
5. **SQL Execution** (optional): Filled SQL → Snowflake database
   <!-- SQL 실행 (선택): 완성된 SQL을 Snowflake 데이터베이스에서 실행 -->

### Key Components
<!-- 핵심 컴포넌트 -->

**text2sql_epi/query_library.py**
- `QueryLibrary`: Manages labeled question-SQL pairs with sentence-transformer embeddings (BAAI/bge-large-en-v1.5)
  <!-- 레이블된 질문-SQL 쌍을 sentence-transformer 임베딩으로 관리 -->
- `MedCodingOnto`: Subclass for medical ontology concept retrieval
  <!-- 의료 온톨로지 개념 검색을 위한 서브클래스 -->
- Uses scikit-learn for cosine similarity-based retrieval
  <!-- scikit-learn의 코사인 유사도 기반 검색 사용 -->

**text2sql_epi/rag.py**
- `Rag`: Base RAG class loading query library and managing configuration
  <!-- 쿼리 라이브러리 로드 및 설정 관리하는 기본 RAG 클래스 -->
- `AgentRag`: Extends Rag with GPT assistant integration for SQL generation
  <!-- SQL 생성을 위한 GPT 어시스턴트 통합으로 Rag 확장 -->

**text2sql_epi/assistants.py**
- `GPTAssistant`: Azure OpenAI async client wrapper with conversation management
  <!-- 대화 관리 기능이 있는 Azure OpenAI 비동기 클라이언트 래퍼 -->
- `MistralAssistant`: Alternative Mistral API support
  <!-- 대안 Mistral API 지원 -->
- Token limit management (8192*2 with 4096 max response)
  <!-- 토큰 제한 관리 (전체 16384, 응답 최대 4096) -->

**text2sql_epi/sql_post_processor.py**
- `MedicalSQLProcessor`: Handles placeholder replacement with concept IDs
  <!-- 플레이스홀더를 개념 ID로 치환 처리 -->
- Pattern matching: `\[([a-z]+)@([a-zA-Z0-9_/\-\(\)\'\\ ]+)\]`
  <!-- 정규표현식으로 [엔티티타입@이름] 패턴 매칭 -->
- Async concept retrieval from medical coding ontology
  <!-- 의료 코딩 온톨로지에서 비동기 개념 검색 -->

**text2sql_epi/prompts.py**
- `prompt_gpt`: Detailed system prompt with OMOP-CDM instructions (17 rules)
  <!-- OMOP-CDM 지침이 포함된 상세 시스템 프롬프트 (17개 규칙) -->
- `entity_masking`: Template for extracting medical entities
  <!-- 의료 엔티티 추출을 위한 템플릿 -->
- `drug_class_keep`: Expands drug class names to individual drugs
  <!-- 약물 클래스명을 개별 약물로 확장 -->

**text2sql_epi/settings.py**
- Pydantic settings loading from `.env.local`
  <!-- .env.local에서 Pydantic 설정 로드 -->
- Required: Snowflake credentials, Azure OpenAI credentials
  <!-- 필수: Snowflake 자격증명, Azure OpenAI 자격증명 -->

### Data Flow
<!-- 데이터 흐름 -->

**Input**: Natural language question
<!-- 입력: 자연어 질문 -->
**Output**: SQL query template (with placeholders) or executable SQL (with concept IDs)
<!-- 출력: SQL 쿼리 템플릿 (플레이스홀더 포함) 또는 실행 가능 SQL (개념 ID 포함) -->

1. `prediction_pipeline.py` → loads RAG agent and SQL processor
   <!-- RAG 에이전트 및 SQL 프로세서 로드 -->
2. `helpers.prepare_gpt_call()` → masks question, retrieves examples, prepares prompt
   <!-- 질문 마스킹, 예제 검색, 프롬프트 준비 -->
3. `assistant.get_response()` → LLM generates SQL with placeholders
   <!-- LLM이 플레이스홀더 포함 SQL 생성 -->
4. `sql_post_processor.post_process_sql_query()` → replaces placeholders (if med_coding=True)
   <!-- 플레이스홀더 치환 (med_coding=True인 경우) -->
5. `rwd_request.run_query()` → executes on Snowflake (if use_db=True)
   <!-- Snowflake에서 실행 (use_db=True인 경우) -->

## Key Technical Details
<!-- 주요 기술 세부사항 -->

### Embedding Model
<!-- 임베딩 모델 -->
- Model: `BAAI/bge-large-en-v1.5` via sentence-transformers
  <!-- sentence-transformers 라이브러리의 BAAI/bge-large-en-v1.5 모델 사용 -->
- Normalized embeddings for cosine similarity
  <!-- 코사인 유사도를 위해 정규화된 임베딩 -->
- RAG uses top_k_screening=10, then re-ranks to top_k_prompt=2
  <!-- RAG는 상위 10개 스크리닝 후 상위 2개로 재순위화 -->

### OMOP-CDM Tables
<!-- OMOP-CDM 테이블들 -->
Primary tables referenced in SQL generation:
<!-- SQL 생성에서 참조되는 주요 테이블들: -->
- `PERSON`, `CONDITION_OCCURRENCE`, `DRUG_EXPOSURE`, `PROCEDURE_OCCURRENCE`, `MEASUREMENT`, `VISIT_OCCURRENCE`, `CONCEPT`

### Medical Vocabularies
<!-- 의료 용어 체계 -->
- Conditions: SNOMED
  <!-- 질환: SNOMED -->
- Procedures: CPT4, SNOMED
  <!-- 시술: CPT4, SNOMED -->
- Drugs: RxNorm, RxNorm Extension
  <!-- 약물: RxNorm, RxNorm Extension -->
- Configured in `prediction_pipeline.py` line 34-38
  <!-- prediction_pipeline.py 34-38줄에 설정됨 -->

### Async Patterns
<!-- 비동기 패턴 -->
All query processing uses `asyncio` for concurrent LLM calls and database queries. Scripts use `asyncio.run()` as entry points.
<!-- 모든 쿼리 처리는 동시 LLM 호출 및 데이터베이스 쿼리를 위해 asyncio 사용. 스크립트는 asyncio.run()을 진입점으로 사용 -->

### Important Files
<!-- 중요 파일들 -->
- **Dataset**: `dataset/text2sql_epi_dataset_omop.xlsx` (labeled Q&A pairs)
  <!-- 레이블된 질문-답변 쌍 -->
- **Medical codes**: `dataset/medcodes_mockup.xlsx` (mockup SNOMED ontology)
  <!-- 목업 SNOMED 온톨로지 -->
- **Output**: `data_out/` directory for pickled embeddings and logs
  <!-- pickle된 임베딩 및 로그를 위한 디렉토리 -->

## Development Notes
<!-- 개발 참고사항 -->

### Environment Variables Required
<!-- 필수 환경 변수 -->
From `settings.py` and `example.env.local`:
- Snowflake: USER, PASSWORD, ACCOUNT_IDENTIFIER, WAREHOUSE, DATABASE
- OpenAI/Azure: API_KEY, API_BASE, API_VERSION
- Azure Auth: TENANT_ID, CLIENT_ID, CLIENT_SECRET
- Optional: MISTRAL_API_KEY

### Assistant Types
<!-- 어시스턴트 타입들 -->
Available in `assistants.py`:
- `gpt4turbo`: Uses engine `gpt-4-turbo-1106-preview-ascent`
- `gpt4`: Uses engine `gpt_4_32k_ascent_0613`
- `gpt35`: Uses engine `gpt-35-turbo-1106-ascent`
- Mistral: `mistral-tiny`, `mistral-small`, `mistral-medium`

### SQL Query Format
<!-- SQL 쿼리 형식 -->
Generated queries use Snowflake dialect. For Google BigQuery execution, table names must be rewritten from `table_name` to `` `bigquery-public-data.cms_synthetic_patient_data_omop.table_name` ``.
<!-- 생성된 쿼리는 Snowflake 방언 사용. Google BigQuery 실행 시 테이블명을 위 형식으로 변경 필요 -->

### Medical Coding Limitation
<!-- 의료 코딩 제한사항 -->
The mockup ontology (`medcodes_mockup.xlsx`) is for demonstration only. Production requires full SNOMED-CT ontology from National Library of Medicine or a vector database like Qdrant.
<!-- 목업 온톨로지는 시연용. 실제 운영 환경에서는 NLM의 전체 SNOMED-CT 온톨로지 또는 Qdrant 같은 벡터 데이터베이스 필요 -->
