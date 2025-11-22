# coding=utf-8
"""
QueryLibrary: RAG(Retrieval-Augmented Generation)를 위한 쿼리 라이브러리
=============================================================================

이 모듈은 Text-to-SQL 시스템의 핵심인 RAG를 구현합니다.

핵심 개념:
-----------
1. **Retrieval-Augmented Generation (RAG)**:
   - LLM이 SQL을 생성할 때 유사한 예제를 참고하도록 하는 기술
   - "검색(Retrieval)" + "생성(Generation)"의 결합
   - 왜 필요한가? LLM은 zero-shot으로 복잡한 SQL을 생성하기 어려움
   - 유사한 예제를 제공하면 정확도가 크게 향상됨 (Few-shot Learning)

2. **Sentence Embeddings (문장 임베딩)**:
   - 자연어 질문을 고차원 벡터로 변환 (예: 1024차원)
   - BAAI/bge-large-en-v1.5 모델 사용
   - 의미적으로 유사한 문장은 벡터 공간에서 가까이 위치
   - 예: "몇 명의 환자?" ≈ "환자 수는?" (벡터 거리가 가까움)

3. **Cosine Similarity (코사인 유사도)**:
   - 두 벡터 사이의 각도를 측정 (-1 ~ 1)
   - 1에 가까울수록 의미가 유사함
   - RAG에서 "가장 유사한 예제"를 찾는 핵심 메트릭

워크플로우:
-----------
1. 학습 데이터의 모든 질문을 임베딩으로 변환 (calc_embedding)
2. 사용자 질문이 들어오면 같은 모델로 임베딩 생성
3. 코사인 유사도로 가장 유사한 질문-SQL 쌍 검색
4. 검색된 예제를 LLM의 프롬프트에 포함 (Few-shot Learning)
5. LLM이 예제를 참고하여 새로운 SQL 생성
"""

__author__ = "Angelo Ziletti"
__maintainer__ = "Angelo Ziletti"
__email__ = "angelo.ziletti@bayer.com"
__date__ = "24/11/23"

import logging
import os.path
import pickle
import time
from concurrent.futures import as_completed, ThreadPoolExecutor
from datetime import date
from typing import Optional

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import normalize
from tqdm import tqdm

tqdm.pandas()

logger = logging.getLogger(__name__)


class QueryLibrary:
    """
    RAG를 위한 쿼리 라이브러리 클래스

    역할:
    -----
    - 레이블된 질문-SQL 쌍을 저장하고 관리
    - 문장 임베딩(Sentence Embeddings)을 계산하고 저장
    - 새로운 질문에 대해 유사한 예제를 검색

    주요 속성:
    ----------
    - df_querylib: 질문-SQL 쌍을 담은 DataFrame
    - embeddings: 모든 질문의 임베딩 벡터들
    - embedding_model: Sentence Transformer 모델

    이론적 배경:
    -----------
    RAG는 다음과 같은 가정에 기반합니다:
    1. 의미적으로 유사한 질문은 유사한 SQL 구조를 가짐
    2. LLM은 예제를 보면 더 정확한 출력을 생성함 (In-Context Learning)
    3. 임베딩 공간에서 가까운 벡터 = 의미적으로 유사한 질문
    """

    def __init__(
        self,
        querylib_name: str,
        source: str,
        querylib_source_file: object,
        col_question: str,
        col_question_masked: str,
        col_query_w_placeholders: str,
        col_query_executable: Optional[str] = None,
        date_live: Optional[date] = None,
    ) -> None:
        """
        QueryLibrary 초기화

        Parameters:
        -----------
        col_question: 원본 질문 컬럼명
        col_question_masked: 마스킹된 질문 컬럼명
            - 예: "How many patients with diabetes?" → "How many patients with CONDITION?"
            - 마스킹 이유: 더 일반화된 패턴 매칭을 위해
        col_query_w_placeholders: 플레이스홀더가 있는 SQL 컬럼명
            - 예: "WHERE condition_concept_id IN ([condition@diabetes])"
        col_query_executable: 실행 가능한 SQL 컬럼명 (선택사항)
        """
        self.querylib_name = querylib_name
        self.date_live = date_live
        self.source = source
        self.col_question = col_question
        self.col_question_masked = col_question_masked
        self.col_query_w_placeholders = col_query_w_placeholders
        self.col_query_executable = col_query_executable

        # Excel에서 레이블된 질문-SQL 쌍을 로드
        if querylib_source_file:
            df_querylib = pd.read_excel(querylib_source_file)
            self.df_querylib = df_querylib
        else:
            self.df_querylib = pd.DataFrame()

        # 임베딩 벡터들을 저장할 리스트
        self.embeddings = []

        # Sentence Transformer 모델 (나중에 로드됨)
        self.embedding_model = None

    def __len__(self):
        return len(self.df_querylib)

    def calc_embedding(
        self, embedding_model_name="BAAI/bge-large-en-v1.5", use_masked=True
    ):
        """
        문장 임베딩(Sentence Embeddings) 계산 - RAG의 핵심 단계

        이론적 배경:
        -----------
        **Sentence Embedding**이란?
        - 자연어 문장을 고차원 벡터로 변환하는 기술
        - 예: "How many patients?" → [0.23, -0.45, 0.67, ..., 0.12] (1024차원)
        - 의미적으로 유사한 문장은 벡터 공간에서 가까이 위치

        **왜 BAAI/bge-large-en-v1.5를 사용하나?**
        - BGE(BAAI General Embedding): 중국 베이징 AI 연구소 개발
        - 영어 텍스트에 대해 SOTA 성능 (MTEB 벤치마크 상위권)
        - 의미 검색(Semantic Search)에 특화됨
        - 1024차원 밀집 벡터 생성

        **normalize_embeddings=True의 의미**:
        - 벡터를 단위 벡터로 정규화 (길이 = 1)
        - 정규화 후에는 코사인 유사도 = 내적(dot product)
        - 계산 속도 향상 (dot product가 cosine보다 빠름)

        **use_masked=True를 사용하는 이유**:
        - 질문을 마스킹하면 더 일반화된 패턴을 학습
        - "당뇨병 환자 수" → "CONDITION 환자 수"
        - 특정 질병명에 덜 민감하고 구조적 유사성에 집중

        Parameters:
        -----------
        embedding_model_name: Sentence Transformer 모델명
        use_masked: True이면 마스킹된 질문 사용, False이면 원본 질문 사용

        Returns:
        --------
        None (self.embeddings에 결과 저장)
        """
        # Sentence Transformer 모델 로드
        # HuggingFace에서 자동으로 다운로드
        embedding_model = SentenceTransformer(embedding_model_name)

        # 마스킹된 질문 vs 원본 질문 선택
        if use_masked:
            col_txt = self.col_question_masked
        else:
            col_txt = self.col_question

        # 모든 질문을 임베딩으로 변환
        # normalize_embeddings=True: 벡터 정규화 (코사인 유사도 계산 최적화)
        embed_series = self.df_querylib[col_txt].progress_apply(
            lambda x: embedding_model.encode(x, normalize_embeddings=True)
        )

        # Series of arrays → 2D numpy 배열로 변환
        # Shape: (질문 개수, 임베딩 차원) 예: (100, 1024)
        embed_matrix = np.stack(embed_series.values)

        logger.info("Dataset embedded. Shape: {}".format(embed_matrix.shape))

        # 임베딩 저장 (모델명과 함께)
        embedding = {
            "model_name": str(embedding_model_name),
            "embed_matrix": embed_matrix,
        }
        self.embeddings.append(embedding)

        logger.info("Embedding calculated with model {}".format(embedding_model_name))
        logger.info(" Embedding matrix shape: {}".format(embed_matrix.shape))
        self.embedding_model = embedding_model

    def save(self, querylib_file):
        # Extract the directory part from the file path
        directory = os.path.dirname(querylib_file)

        # Check if the directory exists, and create it if it doesn't
        if not os.path.exists(directory):
            os.makedirs(directory, exist_ok=True)  # exist_ok=True is to avoid error if the directory already exists

        # Now save the file as before
        with open(querylib_file, "wb") as out_file:
            pickle.dump(self, out_file)

    def load_embedding_model(self, embedding_model_name):
        self.embedding_model = SentenceTransformer(embedding_model_name)

    @staticmethod
    def load(querylib_file):
        try:
            with open(querylib_file, "rb") as out_file:
                query_lib_data = pickle.load(out_file)
                logger.info("Query library data read from {}".format(querylib_file))
            return query_lib_data
        except Exception as e:
            logger.exception("An error occured {}".format(e))
            return None

    def extract_idx_records(self, values_to_extract, source_col):
        idx_records = self.df_querylib.index[
            self.df_querylib[source_col].isin(values_to_extract)
        ].tolist()
        return idx_records

    def extract_embed_matrix(self, value_rows_to_extract, extract_col_name, embedding):
        # Find the rows in the ontology that match name_rows_to_extract
        idx_records = self.extract_idx_records(value_rows_to_extract, extract_col_name)

        # Get the corresponding embedding matrix
        embed_matrix = embedding["embed_matrix"][idx_records]

        # Get the names from the matrix so they match the embeddings
        value_rows_embed = self.df_querylib.loc[idx_records][
            extract_col_name
        ].reset_index(drop=True)

        return embed_matrix, value_rows_embed

    @staticmethod
    def add_separator_to_input_entities(lst, sep="[SEP_P]"):
        joined_list = []
        for inner_list in lst:
            joined_list.append(f" {sep} ".join(inner_list))
        return joined_list

    def get_similar_questions(
        self,
        samples,
        top_k=5,
        sim_threshold=0.95,
        normalize_score=True,
        col_search=None,
        max_rows=1000,
        tmp_dir=None,
        export_txt=False,
    ):
        if col_search is None:
            col_search = self.col_question

        df_querylib_selected = self.df_querylib

        embed_matrix, names_avail = self.extract_embed_matrix(
            value_rows_to_extract=df_querylib_selected[self.col_question].tolist(),
            extract_col_name=self.col_question,
            embedding=self.embeddings[0],
        )

        # Cast the input samples in a dataframe for convenience
        samples_with_sep = self.add_separator_to_input_entities(samples)
        df_input_names = pd.DataFrame(samples_with_sep, columns=[self.col_question])

        df_input_names_list = [
            df_input_names[i : i + max_rows]
            for i in range(0, df_input_names.shape[0], max_rows)
        ]

        df_recap_recs_list = []
        df_recs_list = []

        outfile_recap_recs_list = []
        outfile_recs_list = []

        # Parallel processing for get_similar_names
        with ThreadPoolExecutor() as executor:
            futures = {
                executor.submit(
                    self.get_similar_names,
                    df_input_chunk,
                    names_avail,
                    embed_matrix=embed_matrix,
                    embedding_model=self.embedding_model,
                    col_search=col_search,
                    normalize_score=normalize_score,
                    top_k=top_k,
                    sim_threshold=sim_threshold,
                    export_txt=export_txt,
                ): idx
                for idx, df_input_chunk in enumerate(df_input_names_list)
            }

            for future in as_completed(futures):
                idx = futures[future]
                df_recap_recs, df_recs = future.result()

                if tmp_dir is not None:
                    outfile_recap_recs = os.path.join(tmp_dir, f"recap_recs_{idx}")
                    outfile_recs = os.path.join(tmp_dir, f"recs_{idx}")

                    with open(outfile_recap_recs, "wb") as out_file:
                        pickle.dump(df_recap_recs, out_file)

                    with open(outfile_recs, "wb") as out_file:
                        pickle.dump(df_recs, out_file)

                    outfile_recap_recs_list.append(outfile_recap_recs)
                    outfile_recs_list.append(outfile_recs)

                    del df_recap_recs, df_recs
                else:
                    df_recap_recs_list.append(df_recap_recs)
                    df_recs_list.extend(df_recs)

        if tmp_dir is not None:
            df_recap_recs_list = []
            for outfile_recap in outfile_recap_recs_list:
                with open(outfile_recap, "rb") as out_file:
                    df_recap_recs_list.append(pickle.load(out_file))

            df_recs_list = []
            for outfile_rec in outfile_recs_list:
                with open(outfile_rec, "rb") as out_file:
                    df_recs_list.extend(pickle.load(out_file))

        df_recap_recs = pd.concat(df_recap_recs_list)

        return df_recap_recs, df_recs_list

    def get_similar_names(
        self,
        df,
        classes,
        embed_matrix,
        embedding_model,
        col_search,
        suffix="unsupervised",
        normalize_score=True,
        top_k=20,
        sim_threshold=0.0,
        top_k_limit=None,
        export_txt=True,
    ):
        """
        코사인 유사도 기반 유사 질문 검색 - RAG의 핵심 알고리즘

        이론적 배경:
        -----------
        **코사인 유사도(Cosine Similarity)**:
        - 두 벡터 사이의 각도를 측정하는 메트릭
        - 공식: cos(θ) = (A·B) / (||A|| ||B||)
        - 정규화된 벡터에서는: cos(θ) = A·B (내적과 동일)
        - 범위: -1 (완전 반대) ~ 1 (완전 동일)

        **왜 유클리드 거리가 아닌 코사인 유사도?**
        - 문장 임베딩에서는 방향(의미)이 중요, 크기는 덜 중요
        - "patient" vs "many patients"는 크기는 다르지만 의미는 유사
        - 코사인은 벡터 길이에 무관하게 방향만 비교

        **효율적 구현**:
        1. 배치 임베딩: 한 번에 여러 질문 처리
        2. 행렬 곱셈: text_embeddings @ embed_matrix.T
           - (n_queries, dim) @ (dim, n_library) = (n_queries, n_library)
           - 모든 쌍의 유사도를 한 번에 계산
        3. argpartition: 완전 정렬 대신 top-k만 찾기 (O(n) vs O(n log n))

        **Two-stage Retrieval (2단계 검색)**:
        - top_k_limit으로 먼저 큰 후보군 선택 (예: 100개)
        - 그 중에서 top_k개만 최종 선택 (예: 2개)
        - 이유: 정확도와 효율성의 균형

        Parameters:
        -----------
        df: 검색할 질문들
        classes: 검색 대상 (라이브러리의 질문들)
        embed_matrix: 라이브러리 질문들의 임베딩 행렬
        embedding_model: 새 질문을 임베딩할 모델
        normalize_score: 벡터 정규화 여부
        top_k: 최종 반환할 상위 k개
        top_k_limit: 1차 필터링할 개수

        Returns:
        --------
        df: 검색 결과가 추가된 DataFrame
        df_class_score_list: 각 질문별 유사 질문-점수 쌍 리스트
        """
        if top_k_limit is None:
            top_k_limit = len(classes)

        logger.debug("Retrieving the most similar classes")

        # 공백 제거 (전처리)
        df[col_search] = df[col_search].astype(str).str.strip()

        # 1단계: 새로운 질문들을 임베딩으로 변환
        # 배치 처리로 효율성 향상
        text_embeddings = embedding_model.encode(
            df[self.col_question].tolist(), normalize_embeddings=True
        )

        logger.debug(f"Text embedding size: {text_embeddings.nbytes / 10 ** 6} (Mb)")
        logger.debug(f"text_embedding shape: {text_embeddings.shape}")

        # 벡터 정규화 (코사인 유사도 = 내적으로 변환)
        if normalize_score:
            text_embeddings = normalize(text_embeddings)
            embed_matrix = normalize(embed_matrix)

        # 2단계: 행렬 곱셈으로 모든 유사도 계산
        # text_embeddings: (n_queries, 1024)
        # embed_matrix.T: (1024, n_library)
        # sim_matrix: (n_queries, n_library)
        # sim_matrix[i, j] = query i와 library j의 코사인 유사도
        sim_matrix = text_embeddings @ embed_matrix.T

        logger.debug(f"Similarity matrix size: {sim_matrix.nbytes / 10 ** 6} (Mb)")
        logger.debug(f"sim_matrix shape: {sim_matrix.shape}")

        # 3단계: argpartition으로 top-k 인덱스 찾기 (효율적)
        # -sim_matrix: 내림차순으로 정렬하기 위해 부호 반전
        idx_match_sorted = np.argpartition(-sim_matrix, kth=top_k_limit - 1, axis=1)[
            :, :top_k_limit
        ]

        matched_classes_list = []
        scores_list = []
        code_list = []
        df_class_score_list = []

        # 4단계: 각 질문에 대해 상위 k개 추출
        for idx_input in range(sim_matrix.shape[0]):
            idx_match_input = idx_match_sorted[idx_input]
            # 해당 질문의 유사도 점수들 (상위 k개)
            sim_matrix_row_sorted = -np.partition(
                -sim_matrix[idx_input], kth=top_k_limit - 1
            )[:top_k_limit]
            # 해당 인덱스들의 질문 텍스트
            class_text_sorted = classes[idx_match_input]

            # DataFrame으로 정리
            df_class_scores = pd.DataFrame(
                zip(class_text_sorted, sim_matrix_row_sorted),
                columns=["Class", "Score"],
            )
            # 최종 top_k개만 선택 (점수 높은 순)
            df_class_scores = df_class_scores.nlargest(top_k, "Score")

            matched_classes_list.append(df_class_scores["Class"].tolist())
            scores_list.append(df_class_scores["Score"].tolist())

            df_class_scores[self.col_question] = df_class_scores["Class"]
            code_list.append(df_class_scores[self.col_question].tolist())

            if not export_txt:
                df_class_scores = df_class_scores.drop(
                    ["Class"], axis=1, errors="ignore"
                )

            df_class_score_list.append(df_class_scores)

        # 결과를 원본 DataFrame에 추가
        df[f"rec_{suffix}_questions"] = code_list
        df[f"rec_{suffix}_scores"] = scores_list

        return df, df_class_score_list

    def get_df_recs(self, question, top_k, sim_threshold):
        df_recap_recs, df_recs_list = self.get_similar_questions(
            question,
            top_k=top_k,
            sim_threshold=sim_threshold,
        )

        # here the list is only one element long because we pass only one question
        df_recs_list_merged = []
        for df_recs in df_recs_list:
            df_merged = df_recs.merge(self.df_querylib, on=self.col_question, how="left")
            df_recs_list_merged.append(df_merged)

        # here we only have one question thus the list is always one element
        # TO DO: this is not ideal and it should be improve later
        df_recs_list_out = df_recs_list_merged[0]
        return df_recs_list_out

    async def text_sql_template_for_rag(
        self,
        question_masked,
        top_k_screening,
        top_k_prompt,
        sim_threshold,
        reverse_order=False,
        rag_random=False,  # Parameter for random retrieval
        drop_first=False,  # Parameter to drop the first element
    ):
        df_recs_list_out = self.get_df_recs(
            [[question_masked]],
            top_k=top_k_screening,
            sim_threshold=sim_threshold,
        )

        # If reverse_order is True, reverse the order of the DataFrame
        if reverse_order:
            df_recs_list_out = df_recs_list_out.sort_index(ascending=False)

        # If drop_first is True, drop the first element from the DataFrame
        if drop_first:
            logger.warning("Dropping first element of the retrieved queries")
            df_recs_list_out = df_recs_list_out.drop(df_recs_list_out.index[0])

        # If rag_random is True, randomly select one sample from the top-k
        if rag_random:
            logger.warning("Using random retrieval for RAG")
            df_recs_list_out = df_recs_list_out.sample(n=1)

        # Keep only the top_k_prompt elements
        df_recs_list_out = df_recs_list_out.head(top_k_prompt)

        initial_sentence = "You might find these example queries helpful: "
        # include both question and query in the prompt
        text_sql_template = (
            initial_sentence
            + "\n\n"
            + "\n\n".join(
                f"#Question:\n{rec[self.col_question]}\n#SQL query:\n{rec[self.col_query_w_placeholders]}"
                for rec in df_recs_list_out.to_dict("records")
            )
        )

        return text_sql_template, df_recs_list_out

    @staticmethod
    async def get_masked_question(
        prompts,
        question,
        assistant,
        sleep_sec=3,
        reset_conversation=True,
        mask="DRUG_CLASS",
    ):
        """
        :param prompts: List of prompts
        :param question: User question
        :param assistant: Assistant to use
        :param sleep_sec: Number of seconds to sleep
        :param reset_conversation: True or False to reset the conversation
        :param mask: Mask to apply
        :return: masked question, question
        """
        if reset_conversation:
            assistant.reset_conversation()
        prompt = prompts.entity_masking.format(question=question)
        assistant.add_message(role="user", message=prompt)
        masked_question = await assistant.get_response()
        if mask in masked_question:
            prompt_drug_class = prompts.drug_class_keep.format(question=question)
            question = await assistant.get_response(prompt_drug_class)
            if masked_question.count(mask) > 1 or (
                masked_question.count(mask) == 1 and masked_question.count("DRUG") > 1
            ):
                question += (
                    " Can you output also intermediate results for each drug class?"
                )
            prompt = prompts.entity_masking.format(question=question)
            masked_question = await assistant.get_response(prompt)

        logger.info(f"Masked question: {masked_question}")
        time.sleep(sleep_sec)
        return masked_question, question


class MedCodingOnto(QueryLibrary):
    """
    의료 코딩 온톨로지 - QueryLibrary의 특수화된 버전

    역할:
    -----
    - QueryLibrary를 상속하여 의료 용어 검색에 특화
    - SQL 플레이스홀더를 실제 SNOMED/CPT4/RxNorm 코드로 변환
    - 예: [condition@diabetes] → 201826,443238 (SNOMED 개념 ID들)

    왜 필요한가?:
    ------------
    1. **표준화된 의료 용어**: OMOP-CDM은 표준 의료 용어 체계 사용
       - SNOMED CT: 질환/증상 (예: diabetes mellitus)
       - RxNorm: 약물 (예: metformin)
       - CPT4: 시술 (예: blood test)

    2. **다의어/동의어 문제**:
       - "당뇨" = "diabetes" = "DM" → 모두 같은 SNOMED 코드
       - 임베딩으로 의미적 유사도를 찾아 올바른 코드 매핑

    3. **벡터 검색의 장점**:
       - 정확히 일치하지 않아도 유사한 용어 찾기 가능
       - "heart attack" 검색 → "myocardial infarction" 코드 반환

    작동 방식:
    ----------
    1. 의료 온톨로지(SNOMED 등)의 모든 개념을 임베딩으로 변환
    2. SQL의 [condition@diabetes] 같은 플레이스홀더 발견
    3. "diabetes"를 임베딩으로 변환하여 유사한 개념 검색
    4. 가장 유사한 SNOMED 코드들로 치환
    """
    def __init__(
        self,
        ontolib_name: str,
        source: str,
        ontolib_source_file: object,
        col_text: str,
        date_live: Optional[date] = None,
    ) -> None:
        """
        의료 코딩 온톨로지 초기화

        QueryLibrary를 상속하지만 SQL 관련 컬럼은 None
        (질문-SQL 쌍이 아닌 용어-코드 쌍을 저장하므로)
        """
        super().__init__(
            querylib_name=ontolib_name,
            source=source,
            querylib_source_file=ontolib_source_file,
            col_question=col_text,  # 의료 용어명 (예: "diabetes mellitus")
            col_question_masked=col_text,
            date_live=date_live,
            col_query_w_placeholders=None,  # SQL 없음
            col_query_executable=None  # SQL 없음
        )
        self.querylib_name = ontolib_name
        self.date_live = date_live
        self.source = source
        self.col_question = col_text
        self.col_question_masked = col_text
        self.col_query_w_placeholders = None
        self.col_query_executable = None

        # 의료 온톨로지 파일 로드 (Excel 형식)
        # 예: CONCEPT_NAME | CONCEPT_ID | VOCABULARY_ID
        if ontolib_source_file:
            df_querylib = pd.read_excel(ontolib_source_file)
            self.df_querylib = df_querylib
        else:
            self.df_querylib = pd.DataFrame()

        self.embeddings = []
        self.embedding_model = None

    async def get_similar_codes_from_onto(
            self,
            question_masked,
            top_k_screening,
            top_k_prompt,
            sim_threshold
    ):
        df_recs_list_out = self.get_df_recs(
            [[question_masked]],
            top_k=top_k_screening,
            sim_threshold=sim_threshold,
        )

        # Keep only the top_k_prompt elements
        df_recs_list_out = df_recs_list_out.head(top_k_prompt)

        return df_recs_list_out
