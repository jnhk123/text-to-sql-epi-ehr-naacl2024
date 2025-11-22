"""
RAG 아키텍처: Retrieval-Augmented Generation의 통합 시스템
================================================================

이 모듈은 Text-to-SQL 시스템의 전체 RAG 아키텍처를 조율합니다.

RAG의 전체 흐름:
-----------------
1. **Initialization (초기화)**:
   - QueryLibrary 로드 (레이블된 질문-SQL 쌍 + 임베딩)
   - LLM Assistant 초기화 (GPT-4 등)
   - 설정값 로드 (top_k, similarity threshold 등)

2. **Query Processing (쿼리 처리)**:
   - 사용자 질문 → Entity Masking
   - Masked 질문 → 임베딩 변환
   - 유사한 예제 검색 (코사인 유사도)
   - 검색된 예제 + 시스템 프롬프트 → LLM
   - LLM → SQL 생성

3. **Post-processing (후처리)**:
   - SQL 플레이스홀더 → 실제 의료 코드
   - SQL 실행 (선택사항)
   - 결과 해석

왜 RAG가 필요한가?:
-------------------
**Zero-shot의 한계**:
- LLM만으로는 복잡한 도메인(의료 EHR)의 SQL 생성이 어려움
- OMOP-CDM 스키마는 복잡함 (수십 개 테이블, 수백 개 컬럼)

**Few-shot Learning의 힘**:
- 유사한 예제를 보여주면 정확도가 크게 향상
- "In-Context Learning": LLM이 예제의 패턴을 학습

**RAG의 장점**:
- 동적 예제 선택: 질문에 따라 가장 관련성 높은 예제만 제공
- 메모리 효율: 모든 예제를 프롬프트에 넣지 않음
- 확장성: 새로운 예제 추가가 쉬움
"""

import glob
import os
import sys
from datetime import datetime
import logging

from text2sql_epi import prompts
from text2sql_epi.assistants import create_assistant
from text2sql_epi.query_library import QueryLibrary

logger = logging.getLogger(__name__)


class Rag:
    """
    RAG 기본 클래스 - QueryLibrary 관리

    역할:
    -----
    - QueryLibrary 로드 및 관리
    - 설정값 관리 (top_k, similarity threshold 등)
    - 파일 경로 관리

    클래스 변수:
    -----------
    querylib: 모든 Rag 인스턴스가 공유하는 QueryLibrary
             (메모리 효율성을 위해 싱글톤 패턴)
    """
    querylib = None

    def __init__(self, main_path=None, log_folder=None, querylib_file=None):
        """
        RAG 시스템 초기화

        핵심 설정값:
        -----------
        - top_k_screening=10: 1차로 10개 후보 추출
        - top_k_prompt=2: 최종적으로 2개 예제를 LLM에 제공
        - sim_threshold=0.0: 유사도 임계값 (0.0 = 모든 결과 허용)

        **Two-stage Retrieval의 이유**:
        - 10개 후보 중 2개 선택: 정확도와 프롬프트 길이의 균형
        - 너무 많은 예제: 프롬프트 길이 증가, 비용 상승, 집중력 저하
        - 너무 적은 예제: 다양한 패턴 학습 어려움
        - 최적값은 실험적으로 결정 (논문 참조)
        """
        # 기본 경로 설정
        self.main_path = main_path if main_path is not None else os.getcwd()
        sys.path.append(self.main_path)

        # 로그 폴더 설정
        self.log_folder = (
            log_folder
            if log_folder is not None
            else os.path.join(self.main_path, "logs")
        )

        # QueryLibrary 파일 찾기
        if querylib_file is not None:
            self.querylib_file = querylib_file
        else:
            # 날짜 패턴의 파일들 중 가장 최신 파일 자동 선택
            # 예: querylib_20231215.pkl
            querylib_files = glob.glob(os.path.join(self.main_path, "querylib_*.pkl"))
            querylib_files.sort(
                key=lambda filename: datetime.strptime(
                    filename.split("_")[-1].split(".")[0], "%Y%m%d"
                ),
                reverse=True,
            )
            self.querylib_file = querylib_files[0] if querylib_files else None

        # RAG 하이퍼파라미터
        self.sleep_sec = 2  # API 호출 간 대기 시간 (Rate limiting)
        self.assistant_type = "gpt4turbo"  # 사용할 LLM 모델
        self.top_k_prompt = 2  # LLM에 제공할 최종 예제 개수
        self.top_k_screening = 10  # 1차 검색 후보 개수
        self.sim_threshold = 0.0  # 유사도 임계값 (0 = 제한 없음)

        # QueryLibrary 싱글톤 패턴
        # 여러 Rag 인스턴스가 같은 QueryLibrary 공유 (메모리 절약)
        if Rag.querylib is None:
            Rag.querylib = self.load_querylib()

    def load_querylib(self):
        # Assuming QueryLibrary is a class defined elsewhere
        querylib = QueryLibrary(
            querylib_name="patient_counts",
            source="gold_label_dec_2023",
            querylib_source_file=None,
            col_question="QUESTION",
            col_question_masked="QUESTION_MASKED",
            col_query_w_placeholders="QUERY_SNOWFLAKE_WITH_PLACEHOLDERS",
            col_query_executable="QUERY_SNOWFLAKE_RUNNABLE",
        )

        querylib = querylib.load(querylib_file=self.querylib_file)

        # Assuming an embedding model and logger are defined elsewhere
        querylib.load_embedding_model(embedding_model_name="BAAI/bge-large-en-v1.5")

        logging.info(f"Embedding loaded from {self.querylib_file}")

        return querylib


class AgentRag(Rag):
    """
    Agent 기반 RAG - LLM Assistant와의 통합

    역할:
    -----
    - Rag 클래스를 확장하여 LLM Assistant 추가
    - SQL 생성을 위한 전체 파이프라인 조율
    - 데이터베이스 연결 관리 (선택사항)

    왜 두 개의 Assistant?:
    ---------------------
    1. **self.assistant**: SQL 생성용
       - 시스템 프롬프트: OMOP-CDM SQL 작성 지침
       - Few-shot 예제 포함
       - Temperature=0 (결정론적 출력)

    2. **self.assistant_answers**: 답변 생성용
       - SQL 실행 결과를 자연어로 변환
       - 더 유연한 출력 가능
       - 사용자 친화적 설명 생성

    이론적 배경:
    -----------
    **Multi-Agent System**:
    - 각 Agent가 특정 역할에 특화
    - SQL 생성 vs 결과 해석을 분리
    - 각 단계의 프롬프트 최적화 가능

    **Conversation Context**:
    - Assistant는 대화 히스토리 유지
    - 이전 실패를 바탕으로 재시도 가능
    - 점진적 개선(Iterative Refinement)
    """
    def __init__(self, **kwargs):
        """
        AgentRag 초기화

        Parameters:
        -----------
        database: Snowflake 데이터베이스 연결 (선택사항)
        assistant: 커스텀 SQL 생성 Assistant (선택사항)
        assistant_answers: 커스텀 답변 생성 Assistant (선택사항)
        """
        # 부모 클래스 초기화 (QueryLibrary 로드)
        super().__init__(
            main_path=kwargs.get("main_path"),
            log_folder=kwargs.get("log_folder"),
            querylib_file=kwargs.get("querylib_file"),
        )

        # RAG 하이퍼파라미터 재확인
        self.sleep_sec = 2
        self.top_k_prompt = 2  # 최종 예제 개수
        self.top_k_screening = 10  # 1차 후보 개수
        self.sim_threshold = 0.0  # 유사도 제한 없음

        # OMOP-CDM SQL 생성 프롬프트
        self.prompt = prompts.prompt_gpt

        # 데이터베이스 연결 (선택사항)
        self.database = kwargs.get("database")

        # SQL 생성용 Assistant
        # GPT-4 Turbo 사용 (긴 프롬프트 처리 가능)
        self.assistant = kwargs.get(
            "assistant", create_assistant(assistant_type=self.assistant_type)
        )

        # 답변 생성용 Assistant
        # SQL 결과를 자연어로 변환
        self.assistant_answers = kwargs.get(
            "assistant_answers", create_assistant(assistant_type=self.assistant_type)
        )
