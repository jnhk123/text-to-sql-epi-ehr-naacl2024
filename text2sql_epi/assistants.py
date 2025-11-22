"""
LLM Assistant: GPT-4와의 통합 및 대화 관리
=============================================

이 모듈은 OpenAI GPT-4 API와의 통신을 관리합니다.

핵심 개념:
-----------
1. **Conversation Management (대화 관리)**:
   - LLM과의 대화는 메시지 리스트로 관리
   - 시스템 메시지 + 사용자/어시스턴트 메시지들
   - 대화 히스토리가 길어지면 자동으로 오래된 메시지 삭제

2. **Token Management (토큰 관리)**:
   - LLM API는 토큰 수로 과금
   - 토큰 = 단어의 조각 (예: "running" = "run" + "ning")
   - 프롬프트 + 응답 < 최대 토큰 한도
   - 오버플로우 방지를 위한 자동 관리

3. **Temperature=0**:
   - 결정론적 출력 (같은 입력 → 같은 출력)
   - SQL 생성은 창의성보다 정확성이 중요
   - Temperature=0.7~1.0: 창의적 글쓰기
   - Temperature=0: 기술적 태스크 (코드, SQL 등)

4. **Async/Await**:
   - 비동기 프로그래밍으로 효율성 향상
   - API 대기 시간 동안 다른 작업 가능
   - 여러 API 호출을 병렬로 처리
"""

import json
import logging
import os
from datetime import datetime, timezone
from typing import Optional

import requests
import tiktoken
from openai import AsyncAzureOpenAI

from text2sql_epi.settings import settings

logger = logging.getLogger(__name__)


class GPTAssistant:
    """
    GPT-4 Assistant 래퍼 클래스

    역할:
    -----
    - Azure OpenAI API와의 통신
    - 대화 히스토리 관리
    - 토큰 제한 자동 관리
    - 비동기 API 호출

    토큰 제한:
    ---------
    - token_limit = 16384: 전체 대화 최대 토큰
    - max_response_tokens = 4096: 응답 최대 토큰
    - 입력(프롬프트) + 출력(응답) ≤ token_limit
    - 오버플로우 시 오래된 메시지 자동 삭제

    메시지 구조:
    -----------
    [
        {"role": "system", "content": "You are a SQL expert..."},
        {"role": "user", "content": "How many patients..."},
        {"role": "assistant", "content": "SELECT COUNT(*)..."},
        ...
    ]
    """
    def __init__(self, engine=None):
        """
        GPTAssistant 초기화

        Parameters:
        -----------
        engine: GPT 모델명 (예: "gpt-4-turbo-1106-preview-ascent")
        """
        self.engine = engine

        # 시스템 메시지: LLM의 역할과 행동 정의
        # 모든 대화의 첫 메시지로 고정
        self.system_message = {
            "role": "system",
            "content": "You are a helpful assistant.",
        }

        # 토큰 제한
        self.max_response_tokens = 4096  # 응답 최대 길이
        self.token_limit = 8192 * 2  # 전체 대화 최대 길이 (16384)

        # 대화 히스토리 (시스템 메시지로 시작)
        self.conversation = [self.system_message]

        # Azure OpenAI 비동기 클라이언트
        self.client = AsyncAzureOpenAI(
            api_key=settings.OPENAI_API_KEY,
            api_version=settings.OPENAI_API_VERSION,
            azure_endpoint=settings.OPENAI_API_BASE,
        )

    def num_tokens_from_messages(self, messages):
        """
        메시지들의 총 토큰 수 계산

        이론적 배경:
        -----------
        **Tokenization (토큰화)**:
        - 텍스트를 작은 단위(토큰)로 분할
        - GPT-4는 BPE(Byte Pair Encoding) 사용
        - 예: "unhappiness" → ["un", "happiness"]
        - 영어 평균: 1 토큰 ≈ 0.75 단어

        **API 비용**:
        - 입력 토큰 + 출력 토큰 = 총 비용
        - 토큰 관리는 비용 최적화에 중요

        **포맷 오버헤드**:
        - 각 메시지마다 4토큰 추가 (포맷용)
        - <im_start>role\ncontent<im_end>
        """
        encoding = tiktoken.encoding_for_model("gpt-4-32k")
        num_tokens = 0
        for message in messages:
            # 메시지 포맷 오버헤드
            num_tokens += 4  # <im_start>{role/name}\n{content}<im_end>\n
            for key, value in message.items():
                num_tokens += len(encoding.encode(value))
                if key == "name":
                    num_tokens += -1  # name이 있으면 role 생략
        num_tokens += 2  # 응답 시작 토큰
        return num_tokens

    def add_message(self, role, message):
        """
        대화에 새 메시지 추가

        Parameters:
        -----------
        role: "system", "user", "assistant" 중 하나
        message: 메시지 내용
        """
        self.conversation.append({"role": role, "content": message})
        self.manage_conversation_length()  # 토큰 제한 체크

    def reset_conversation(self):
        """
        대화 히스토리 초기화 (시스템 메시지만 남김)

        사용 시나리오:
        -------------
        - 새로운 질문 시작
        - 이전 대화 컨텍스트가 불필요할 때
        - 토큰 절약
        """
        self.conversation = [self.system_message]

    def manage_conversation_length(self):
        """
        토큰 제한 관리 - 자동 메시지 삭제

        작동 방식:
        ---------
        1. 현재 대화의 총 토큰 수 계산
        2. (대화 토큰 + 응답 토큰) > 제한 시:
           - 가장 오래된 메시지 삭제 (시스템 메시지 제외)
           - conversation[1] 삭제 (conversation[0]은 시스템 메시지)
        3. 제한 이하가 될 때까지 반복

        왜 필요한가?:
        ------------
        - GPT-4 Turbo: 128K 토큰 지원하지만 비용 문제
        - RAG에서는 긴 예제가 포함되어 토큰이 빠르게 증가
        - 자동 관리로 오버플로우 에러 방지
        """
        conv_history_tokens = self.num_tokens_from_messages(self.conversation)

        while conv_history_tokens + self.max_response_tokens >= self.token_limit:
            # 시스템 메시지(index 0)는 유지, 다음 메시지부터 삭제
            del self.conversation[1]
            conv_history_tokens = self.num_tokens_from_messages(self.conversation)

    async def get_response(self, prompt: Optional[str] = None):
        """
        GPT-4 API 호출 및 응답 반환 (비동기)

        이론적 배경:
        -----------
        **Temperature=0의 의미**:
        - Sampling 전략: 다음 토큰 선택 방식
        - Temperature=0: 항상 가장 확률 높은 토큰 선택 (결정론적)
        - Temperature>0: 확률 분포에서 샘플링 (랜덤성)
        - SQL 생성은 정확성이 중요 → Temperature=0

        **max_tokens**:
        - 응답 최대 길이 제한
        - 4096 토큰 = 약 3000 단어
        - SQL 쿼리는 보통 짧지만 복잡한 경우 대비

        **Async/Await**:
        - API 호출은 네트워크 I/O (느림)
        - await: 응답 기다리는 동안 다른 작업 가능
        - 여러 호출을 병렬 처리 가능

        Parameters:
        -----------
        prompt: 일회성 질문 (대화 히스토리에 추가 안 함)
                None이면 현재 대화 히스토리 사용

        Returns:
        --------
        응답 텍스트 (str)
        """
        # prompt가 주어지면 일회성 호출, 아니면 대화 히스토리 사용
        messages = (
            [{"role": "user", "content": prompt}]
            if prompt is not None
            else self.conversation
        )
        try:
            # Azure OpenAI API 비동기 호출
            response = await self.client.chat.completions.create(
                model=self.engine,
                temperature=0,  # 결정론적 출력
                messages=messages,
                max_tokens=self.max_response_tokens,
            )
        except Exception as err:
            logger.exception("An error occurred.")
            raise err

        # 로깅: API 사용량, 비용 추적용
        logger.info(
            f"Successful GPT response! endpoint: {settings.OPENAI_API_BASE}, model: {self.engine}, usage: {str(response.usage)}, utc-timestamp: {datetime.now(timezone.utc).strftime('%Y.%m.%d %H:%M')}, message:{str(messages)}, response-content: {response.choices[0].message.content}"
        )

        # prompt=None이면 대화 히스토리에 응답 추가
        if prompt is None:
            self.add_message(
                role="assistant", message=response.choices[0].message.content
            )

        return response.choices[0].message.content

    async def get_response_json(self, prompt: Optional[str] = None):
        messages = (
            [{"role": "user", "content": prompt}]
            if prompt is not None
            else self.conversation
        )
        logger.info(
            f"Sending GPT request... endpoint: {settings.OPENAI_API_BASE}, model: {self.engine}, message-tokens: {self.num_tokens_from_messages(messages)}, max_response_tokens: {self.max_response_tokens}, utc-timestamp: {datetime.now(timezone.utc).strftime('%Y.%m.%d %H:%M')}, message:{str(messages)}"
        )
        try:
            response = await self.client.chat.completions.create(
                model=self.engine,
                response_format={"type": "json_object"},
                temperature=0,
                messages=messages,
                max_tokens=self.max_response_tokens,
            )
        except Exception as err:
            logger.exception("An error occurred")
            raise err
        logger.info(
            f"Successful GPT response! endpoint: {settings.OPENAI_API_BASE}, model: {self.engine}, message-tokens: {self.num_tokens_from_messages(messages)}, max_response_tokens: {self.max_response_tokens}, utc-timestamp: {datetime.now(timezone.utc).strftime('%Y.%m.%d %H:%M')}, message:{str(messages)}, response-content: {response.choices[0].message.content}"
        )
        if prompt is None:
            self.add_message(
                role="assistant", message=response.choices[0].message.content
            )

        return response.choices[0].message.content


class MistralAssistant:
    def __init__(self, model, mistral_api_key=None):

        if mistral_api_key is None:
            self.mistral_api_key = os.getenv("MISTRAL_API_KEY")
        else:
            self.mistral_api_key = mistral_api_key
        self.url = "https://api.mistral.ai/v1/chat/completions"
        self.model = model

    def get_response(self, message):
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Authorization": f"Bearer {self.mistral_api_key}",
        }

        data = {"model": self.model, "messages": [{"role": "user", "content": message}]}

        response = requests.post(self.url, headers=headers, data=json.dumps(data))

        if response.status_code == 200:
            return response.json()["choices"][0]["message"]["content"]
        else:
            return response.text

    def reset_conversation(self):
        pass


def get_engine_from_assistant_type(assistant_type):
    if assistant_type == "gpt4turbo":
        assistant_engine = "gpt-4-turbo-1106-preview-ascent"
    elif assistant_type == "gpt4turbo-south":
        assistant_engine = "gpt-4-turbo-0125-preview-ascent"
    elif assistant_type == "gpt4":
        assistant_engine = "gpt_4_32k_ascent_0613"
    elif assistant_type == "gpt35":
        assistant_engine = "gpt-35-turbo-1106-ascent"
    else:
        assistant_engine = None
    return assistant_engine


def create_assistant(assistant_type):
    assistant_classes = {
        "gpt4turbo": GPTAssistant,
        "gpt4": GPTAssistant,
        "gpt35": GPTAssistant,
        "mistral-tiny": MistralAssistant,
        "mistral-small": MistralAssistant,
        "mistral-medium": MistralAssistant,
    }

    engine = get_engine_from_assistant_type(assistant_type)

    if isinstance(assistant_type, str) and assistant_type in assistant_classes:
        if (
            assistant_type == "gpt4"
            or assistant_type == "gpt4turbo"
            or assistant_type == "gpt4turbo-south"
            or assistant_type == "gpt35"
        ):
            assistant = assistant_classes[assistant_type](engine=engine)
        elif (
            assistant_type == "mistral-tiny"
            or assistant_type == "mistral-small"
            or assistant_type == "mistral-medium"
        ):
            assistant = assistant_classes[assistant_type](model=assistant_type)
        else:
            assistant = assistant_classes[assistant_type]()
        return assistant
    else:
        logger.exception("Please specify a valid assistant")
        return None
