"""
Prediction Pipeline: Text-to-SQL 전체 파이프라인
================================================

이 스크립트는 전체 시스템을 통합하여 질문 → SQL → 실행 → 답변까지 처리합니다.

전체 흐름 (End-to-End):
-----------------------
1. **Entity Masking** (엔티티 마스킹):
   - 질문: "How many patients with diabetes?"
   - 마스킹: "How many patients with CONDITION?"
   - 목적: 더 일반화된 패턴 검색

2. **RAG Retrieval** (검색):
   - 마스킹된 질문을 임베딩으로 변환
   - 코사인 유사도로 유사 예제 2개 검색
   - 예제 + 시스템 프롬프트 조합

3. **SQL Generation** (생성):
   - LLM(GPT-4)에 프롬프트 전송
   - 플레이스홀더 포함 SQL 템플릿 생성
   - 예: `WHERE condition_concept_id IN ([condition@diabetes])`

4. **Medical Coding** (의료 코딩, 선택사항):
   - 플레이스홀더를 실제 SNOMED 코드로 치환
   - 임베딩으로 diabetes → 201826,443238
   - 실행 가능한 SQL 완성

5. **SQL Execution** (실행, 선택사항):
   - Snowflake 데이터베이스에서 쿼리 실행
   - 결과를 DataFrame으로 반환

6. **Answer Generation** (답변 생성):
   - SQL 결과를 자연어로 변환
   - 사용자 친화적 답변 생성

주요 옵션:
----------
- --med_coding: 의료 코딩 활성화 (플레이스홀더 치환)
- --use_db: 데이터베이스 실행 활성화
- --question: 사용자 질문
"""

import sys
import asyncio
from dotenv import load_dotenv
import argparse
import os
from os.path import join, dirname
import time

main_path = dirname(os.getcwd())
src_folder = os.path.join(main_path, "text2sql_epi")

sys.path.append(main_path)
sys.path.append(src_folder)

dotenv_path = join(main_path, ".env.local")
load_dotenv(dotenv_path)

from text2sql_epi.settings import settings
from text2sql_epi.rag import AgentRag
from text2sql_epi.sql_post_processor import MedicalSQLProcessor
from text2sql_epi import helpers
from text2sql_epi.snowflake_session import get_db


async def end2end_pred_pipeline_ds(
    input_question, main_path_rag, querylib_file_rag, log_folder, med_coding=False, use_db=False,
        medcodeonto_file=None
):
    """
    전체 파이프라인 실행 함수

    Parameters:
    -----------
    input_question: 사용자의 자연어 질문
    med_coding: True면 플레이스홀더를 SNOMED 코드로 치환
    use_db: True면 Snowflake에서 실제 실행
    medcodeonto_file: 의료 온톨로지 파일 경로

    Returns:
    --------
    None (결과는 콘솔에 출력)
    """

    print(f"Use medical coding: {med_coding}")

    print(f"Use Snowflake database: {use_db}")

    selected_coding = {
        "condition": ["SNOMED"],
        "procedure": ["CPT4", "SNOMED"],
        "drug": ["RxNorm", "RxNorm Extension"],
    }

    time.sleep(1)

    rag_agent = AgentRag(
        main_path=main_path_rag, log_folder=log_folder, querylib_file=querylib_file_rag
    )

    med_sql_processor = MedicalSQLProcessor(assistant=rag_agent.assistant)

    initial_prompt, text_sql_template, df_recs_list_out, question_masked = (
        await helpers.prepare_gpt_call(input_question, rag_agent)
    )
    gpt_answer = await rag_agent.assistant.get_response()
    df_recs_list_out = df_recs_list_out.astype({"DATE_LABELLED": str})

    query_template_pred = med_sql_processor.parse_sql_from_response(gpt_answer)

    print(f"Question: {input_question}\n")
    print(f"SQL template:\n {query_template_pred}\n")

    if med_coding:
        from text2sql_epi.query_library import MedCodingOnto
        medcodeonto = MedCodingOnto(
            ontolib_name="medcodes_mockup",
            source="medcodes_mockup",
            ontolib_source_file=None,
            col_text="CONCEPT_NAME"
        )

        print(f"Loading embedding from {medcodeonto_file}")
        medcodeonto = medcodeonto.load(querylib_file=medcodeonto_file)

        query_filled_pred = await med_sql_processor.post_process_sql_query(
            query_template_pred,
            sleep_sec=rag_agent.sleep_sec,
            explorer_concepts=None,
            selected_coding=selected_coding,
            rag=rag_agent,
            medcodeonto=medcodeonto
        )

        print(f"SQL filled:\n {query_filled_pred}\n")
    else:
        query_filled_pred = None

    if use_db and query_filled_pred is not None:
        db = next(get_db(settings.SNOWFLAKE_DATABASE))

        new_prompt = rag_agent.assistant.conversation

        rwd_request_pred = helpers.prepare_rwd_request(
            input_question,
            query_filled_pred,
            query_template_pred,
            question_masked,
            df_recs_list_out,
            new_prompt,
        )

        df = await rwd_request_pred.run_query(
            query_filled_pred,
            db=db,
            assistant=rag_agent.assistant,
            max_retries=5,
            reset_conversation=False,
        )

        await rwd_request_pred.get_answer(rag_agent.assistant_answers)
        answer = rwd_request_pred.answer

        print(f"Database: {settings.SNOWFLAKE_DATABASE}\n")
        print(f"Answer: {answer}\n")


if __name__ == "__main__":

    # in_folder = os.path.join(main_path, "dataset")
    out_folder = os.path.join(main_path, "data_out")

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--output_path",
        default=out_folder,
        help="path where the query lib will be generated",
        type=str,
    )
    parser.add_argument(
        "--med_coding",
        default=False,
        help="Retrieve medical codes for the medical entities in the generated query"
    )
    parser.add_argument(
        "--use_db",
        default=False,
        help="Use Snowflake database for querying. Only works if a Snowflake database is connected."
    )

    parser.add_argument(
        "--question",
        help="Add here your question",
        type=str
    )

    args = parser.parse_args()

    querylib_file = os.path.join(out_folder, "querylib.pkl")
    medcodeonto_file_loaded = os.path.join(out_folder, "medcodes_onto.pkl")

    asyncio.run(
        end2end_pred_pipeline_ds(
            input_question=args.question,
            use_db=args.use_db,
            main_path_rag=main_path,
            log_folder=out_folder,
            med_coding=args.med_coding,
            querylib_file_rag=os.path.join(out_folder, "querylib.pkl"),
            medcodeonto_file=medcodeonto_file_loaded,
        )
    )
