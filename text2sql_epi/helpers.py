"""
Helpers: 유틸리티 함수 모음
============================

이 모듈은 파이프라인의 각 단계를 조율하는 헬퍼 함수들을 제공합니다.

주요 함수:
----------
1. prepare_gpt_call():
   - 질문 마스킹
   - RAG 검색
   - 프롬프트 조합
   - Assistant에 메시지 추가

2. get_text_sql_template_for_rag():
   - 유사 질문-SQL 쌍 검색
   - 프롬프트 형식으로 포맷팅

3. prepare_rwd_request():
   - SQL 실행 요청 객체 생성
   - 메타데이터 설정

역할:
-----
- 복잡한 파이프라인을 간단한 함수 호출로 추상화
- 코드 재사용성 향상
- 각 단계의 책임 분리
"""

import logging
from typing import Optional

import pandas as pd

from text2sql_epi.rag import Rag
from text2sql_epi.rwd_request import RWDRequest

from text2sql_epi import prompts

logger = logging.getLogger(__name__)


def prepare_prediction(user_input: str, prompt: str):
    new_prompt = prompt.replace("${question}", user_input.replace("'", "\\'"))
    return new_prompt


async def get_text_sql_template_for_rag(
    question_masked: str,
    rag: Rag,
    rag_random: Optional[bool] = None,
    drop_first: Optional[bool] = None,
):
    params_dict = {
        "question_masked": question_masked,
        "top_k_screening": rag.top_k_screening,
        "top_k_prompt": rag.top_k_prompt,
        "sim_threshold": rag.sim_threshold,
    }

    if rag_random is not None:
        params_dict["rag_random"] = rag_random
    if drop_first is not None:
        params_dict["drop_first"] = drop_first

    (text_sql_template, df_recs_list_out) = (
        await rag.querylib.text_sql_template_for_rag(**params_dict)
    )
    return text_sql_template, df_recs_list_out


def prepare_rwd_request(
    question: str,
    query_filled_pred: str,
    query_template_pred: str,
    question_masked: str,
    df_recs_list_out: pd.DataFrame,
    new_prompt: str,
):
    rwd_request_pred = RWDRequest(
        question=question,
        query_filled=query_filled_pred,
        query_template=query_template_pred,
    )
    rwd_request_pred.rag = True
    rwd_request_pred.question_masked = question_masked
    rwd_request_pred.query_df_retrieved_rag = df_recs_list_out
    rwd_request_pred.rag_top_similarity = df_recs_list_out["Score"].max()
    rwd_request_pred.prompt = new_prompt
    return rwd_request_pred


async def prepare_gpt_call(user_input: str, rag_agent):
    """
    GPT 호출 전 프롬프트 준비 - RAG 파이프라인의 핵심

    작동 순서:
    ---------
    1. **Entity Masking (엔티티 마스킹)**:
       - LLM에게 질문하여 의료 용어 추출
       - "diabetes" → "CONDITION"으로 마스킹
       - 더 일반화된 패턴 검색 가능

    2. **Prompt Template (프롬프트 템플릿)**:
       - 시스템 프롬프트(OMOP-CDM 지침)
       - 사용자 질문 삽입

    3. **RAG Retrieval (유사 예제 검색)**:
       - 마스킹된 질문으로 임베딩 생성
       - 코사인 유사도로 상위 2개 예제 검색
       - 예제를 Few-shot 형식으로 포맷팅

    4. **Message Assembly (메시지 조합)**:
       - Assistant의 대화 히스토리에 추가:
         * 시스템 프롬프트 (역할 정의 + OMOP 규칙)
         * Few-shot 예제 (유사 질문-SQL 쌍 2개)
       - 다음 API 호출 시 모두 포함되어 전송

    이론적 배경:
    -----------
    **In-Context Learning**:
    - LLM은 프롬프트 내 예제를 보고 패턴 학습
    - 별도 fine-tuning 없이 Few-shot으로 성능 향상
    - 예제 품질이 출력 품질을 크게 좌우

    **RAG vs Static Few-shot**:
    - Static: 항상 같은 예제 (비효율)
    - RAG: 질문에 따라 가장 관련된 예제 (효율)

    Parameters:
    -----------
    user_input: 사용자의 원본 질문
    rag_agent: AgentRag 인스턴스

    Returns:
    --------
    - initial_prompt: 시스템 프롬프트 + 질문
    - text_sql_template: Few-shot 예제 텍스트
    - df_recs_list_out: 검색된 예제 DataFrame
    - question_masked: 마스킹된 질문
    """
    # 1단계: 엔티티 마스킹
    # "How many patients with diabetes?" → "How many patients with CONDITION?"
    question_masked, question = await rag_agent.querylib.get_masked_question(
        prompts=prompts, question=user_input, assistant=rag_agent.assistant
    )

    # 2단계: 시스템 프롬프트에 질문 삽입
    initial_prompt = prepare_prediction(
        question, prompt=prompts.prompt_gpt
    )

    # 3단계: RAG로 유사 예제 검색
    # 코사인 유사도 기반, 상위 2개 반환
    text_sql_template, df_recs_list_out = (
        await get_text_sql_template_for_rag(
            question_masked=question_masked, rag=rag_agent
        )
    )

    # 4단계: Assistant 대화 히스토리에 추가
    # 다음 API 호출 시 모두 포함됨
    add_messages_to_assistant([initial_prompt, text_sql_template], rag_agent.assistant)

    return initial_prompt, text_sql_template, df_recs_list_out, question_masked


def add_messages_to_assistant(messages: list, assistant=None):
    for message in messages:
        role = "system"
        assistant.add_message(role=role, message=message)
