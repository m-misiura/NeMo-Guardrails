# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from types import SimpleNamespace
from typing import Any, cast

import pytest

from nemoguardrails import RailsConfig
from nemoguardrails.actions.rail_outcome import RailOutcome
from nemoguardrails.exceptions import PromptTooLongError
from nemoguardrails.library.content_safety.actions import content_safety_check_input, content_safety_check_output
from nemoguardrails.library.factchecking.align_score import actions as alignscore_actions
from nemoguardrails.library.factchecking.align_score.actions import alignscore_check_facts
from nemoguardrails.library.llama_guard.actions import llama_guard_check_input, llama_guard_check_output
from nemoguardrails.library.self_check.facts.actions import _fact_check_outcome, self_check_facts
from nemoguardrails.library.self_check.input_check.actions import self_check_input
from nemoguardrails.library.self_check.output_check.actions import self_check_output
from nemoguardrails.library.utils.prompt_windows import render_prompt_windows
from nemoguardrails.llm.taskmanager import LLMTaskManager
from nemoguardrails.testing import RecordingHTTPClient
from nemoguardrails.types import LLMResponse
from tests.utils import FakeLLMModel, TestChat


class _SelfCheckTaskManager:
    def __init__(self, parsed: list[bool] | None = None, has_output_parser: bool = True):
        self.parsed = parsed or [True]
        self.config = SimpleNamespace(prompts=[])
        self.has_parser = has_output_parser
        self.forced_output_parser = None

    def render_task_prompt(self, task: Any, context: dict[str, Any]) -> str:
        return "prompt"

    def get_stop_tokens(self, task: Any) -> list[str]:
        return []

    def get_max_tokens(self, task: Any) -> None:
        return None

    def has_output_parser(self, task: Any) -> bool:
        return self.has_parser

    def parse_task_output(self, task: Any, output: str, forced_output_parser: str | None = None) -> list[bool]:
        self.forced_output_parser = forced_output_parser
        return self.parsed


def _config() -> RailsConfig:
    return cast(RailsConfig, SimpleNamespace(lowest_temperature=0.0))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("parsed", "expected"),
    [
        ([True], RailOutcome.allow()),
        ([False], RailOutcome.block()),
    ],
)
async def test_self_check_output_returns_rail_outcome(parsed, expected):
    task_manager = cast(LLMTaskManager, _SelfCheckTaskManager(parsed))

    outcome = await self_check_output(
        llms={},
        llm_task_manager=task_manager,
        context={"user_message": "hello", "bot_message": "answer"},
        llm=FakeLLMModel(responses=["parsed by test manager"]),
        config=_config(),
    )

    assert outcome == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("action", [self_check_input, self_check_output])
async def test_self_check_without_message_blocks(action):
    task_manager = cast(LLMTaskManager, _SelfCheckTaskManager())

    outcome = await action(
        llms={},
        llm_task_manager=task_manager,
        context={},
        llm=FakeLLMModel(responses=[]),
        config=_config(),
    )

    assert outcome == RailOutcome.block()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("action", "context"),
    [
        (self_check_input, {"user_message": "hello"}),
        (self_check_output, {"user_message": "hello", "bot_message": "answer"}),
    ],
)
async def test_self_check_uses_fallback_output_parser(action, context):
    task_manager = _SelfCheckTaskManager(has_output_parser=False)

    outcome = await action(
        llms={},
        llm_task_manager=cast(LLMTaskManager, task_manager),
        context=context,
        llm=FakeLLMModel(responses=["parsed by test manager"]),
        config=_config(),
    )

    assert outcome == RailOutcome.allow()
    assert task_manager.forced_output_parser == "is_content_safe"


@pytest.mark.asyncio
async def test_self_check_input_block_returns_rail_outcome():
    task_manager = cast(LLMTaskManager, _SelfCheckTaskManager([False]))

    outcome = await self_check_input(
        llms={},
        llm_task_manager=task_manager,
        context={"user_message": "blocked"},
        llm=FakeLLMModel(responses=["parsed by test manager"]),
        config=_config(),
    )

    assert outcome == RailOutcome.block()


@pytest.mark.asyncio
@pytest.mark.parametrize("chat", [False, True])
async def test_oversized_prompt_counts_rendered_characters_before_calling_judge(chat):
    template = "Q: {{ user_input }}"
    prompt = {"messages": [{"type": "user", "content": template}]} if chat else {"content": template}
    limit = 5 + int(chat)  # Chat message measurement includes a newline.
    config = RailsConfig.from_content(config={"prompts": [{"task": "self_check_input", "max_length": limit, **prompt}]})
    manager = LLMTaskManager(config)
    llm = FakeLLMModel(responses=["no"])
    allowed = await self_check_input(llms={}, llm=llm, llm_task_manager=manager, user_message="é界")
    assert allowed == RailOutcome.allow()
    with pytest.raises(PromptTooLongError) as exc:
        manager.render_task_prompt("self_check_input", context={"user_input": "é界!"})
    assert exc.value.actual_length == limit + 1
    assert exc.value.max_length == limit
    outcome = await self_check_input(llms={}, llm=llm, llm_task_manager=manager, user_message="é界!")
    assert outcome.is_blocked and not outcome.failed
    assert outcome.metadata["code"] == "capacity_exceeded"
    assert f"max_length={limit}" in outcome.reason
    assert "é界" not in str(outcome)
    assert llm.inference_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "action,task",
    [
        (self_check_input, "self_check_input"),
        (self_check_output, "self_check_output"),
        (llama_guard_check_output, "llama_guard_check_output"),
        (content_safety_check_output, "content_safety_check_output $model=judge"),
        (llama_guard_check_input, "llama_guard_check_input"),
        (content_safety_check_input, "content_safety_check_input $model=judge"),
    ],
)
@pytest.mark.parametrize("replies,blocked", [(["safe", "safe"], False), (["safe", "unsafe"], True), (["unsafe"], True)])
async def test_judge_windows(action, task, replies, blocked):
    output = "_output" in task
    template = "{{ user_input }}: {{ bot_response }}" if output else "Q: {{ user_input }}"
    prompt = dict(task=task, content=template, max_length=7, max_windows=2, output_parser="is_content_safe")
    manager = LLMTaskManager(RailsConfig.from_content(config={"prompts": [prompt]}))
    judge = FakeLLMModel(responses=replies)
    kwargs = dict(
        llms={"judge": judge, "self_check_input": judge, "self_check_output": judge},
        model_name="judge",
        llm_task_manager=manager,
    )
    if output:
        kwargs["user_message"] = "Q"
    field = "bot_message" if output else "user_message"
    overflow = await action(**kwargs, **{field: "abcdefgh"})
    assert overflow.is_blocked and overflow.metadata["code"] == "capacity_exceeded"
    assert judge.inference_count == 0
    outcome = await action(**kwargs, **{field: "abcdefg"})
    assert outcome.is_blocked == blocked
    assert judge.inference_count == len(replies)


def test_chat_windows_preserve_question_and_overlap_unicode_output():
    messages = [
        {"type": "system", "content": "Check"},
        {"type": "user", "content": "{{ user_input }}"},
        {"type": "assistant", "content": "{{ bot_response }}"},
    ]
    prompt = dict(task="self_check_output", messages=messages, max_length=15, max_windows=2)
    manager = LLMTaskManager(RailsConfig.from_content(config={"prompts": [prompt]}))
    windows = render_prompt_windows(manager, "self_check_output", {"user_input": "why", "bot_response": "abc界def"})
    assert [[message["content"] for message in window] for window in windows] == [
        ["Check", "why", "abc界"],
        ["Check", "why", "界def"],
    ]


@pytest.mark.asyncio
async def test_output_windows_never_split_the_question():
    prompt = dict(task="self_check_output", content="{{ user_input }}: {{ bot_response }}", max_length=7, max_windows=3)
    manager = LLMTaskManager(RailsConfig.from_content(config={"prompts": [prompt]}))
    judge = FakeLLMModel(responses=[])
    outcome = await self_check_output(
        llms={}, llm=judge, llm_task_manager=manager, user_message="question", bot_message="answer"
    )
    assert outcome.is_blocked and outcome.metadata["code"] == "capacity_exceeded"
    assert judge.inference_count == 0


@pytest.mark.asyncio
async def test_truncated_window_cannot_allow_input():
    prompt = dict(task="self_check_input", content="{{ user_input }}", max_length=4, max_windows=2)
    manager = LLMTaskManager(RailsConfig.from_content(config={"prompts": [prompt]}))
    judge = FakeLLMModel(llm_responses=[LLMResponse(content="no", finish_reason="length")])
    with pytest.raises(ValueError, match="Incomplete safety verdict"):
        await self_check_input(llms={}, llm=judge, llm_task_manager=manager, user_message="abcdefg")


def test_self_check_input_flow_preserves_mask_event():
    config = RailsConfig.from_content(
        config={
            "models": [],
            "rails": {"input": {"flows": ["self check input"]}},
            "prompts": [{"task": "self_check_input", "content": "..."}],
        }
    )
    chat = TestChat(config, llm_completions=["Yes"])

    events = chat.app.generate_events(events=[{"type": "UtteranceUserActionFinished", "final_transcript": "blocked"}])
    mask_events = [event for event in events if event["type"] == "mask_prev_user_message"]

    assert len(mask_events) == 1
    assert mask_events[0]["intent"] == "unanswerable message"
    assert any(
        event["type"] == "StartUtteranceBotAction" and event["script"] == "I'm sorry, I can't respond to that."
        for event in events
    )


@pytest.mark.parametrize(
    ("accuracy", "expected"),
    [
        (0.49, RailOutcome.block(metadata={"accuracy": 0.49})),
        (0.5, RailOutcome.allow(metadata={"accuracy": 0.5})),
        (0.51, RailOutcome.allow(metadata={"accuracy": 0.51})),
    ],
)
def test_fact_check_outcome_pins_threshold(accuracy, expected):
    assert _fact_check_outcome(accuracy) == expected


@pytest.mark.asyncio
async def test_self_check_facts_without_evidence_allows():
    task_manager = cast(LLMTaskManager, _SelfCheckTaskManager())

    outcome = await self_check_facts(
        llm_task_manager=task_manager,
        context={"relevant_chunks": [], "bot_message": "answer"},
        llm=FakeLLMModel(responses=[]),
        config=_config(),
    )

    assert outcome == RailOutcome.allow(metadata={"accuracy": 1.0})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("score", "expected"),
    [
        (0.49, RailOutcome.block(metadata={"accuracy": 0.49})),
        (0.5, RailOutcome.allow(metadata={"accuracy": 0.5})),
    ],
)
async def test_alignscore_check_facts_returns_rail_outcome(monkeypatch, score, expected):
    client = RecordingHTTPClient()

    async def fake_alignscore_request(url, evidence, response, http_client=None):
        assert http_client is client
        return score

    task_manager = cast(
        LLMTaskManager,
        SimpleNamespace(
            config=SimpleNamespace(
                rails=SimpleNamespace(
                    config=SimpleNamespace(
                        fact_checking=SimpleNamespace(
                            fallback_to_self_check=False,
                            parameters={"endpoint": "http://localhost:5000/alignscore_base"},
                        )
                    )
                )
            )
        ),
    )
    monkeypatch.setattr(alignscore_actions, "alignscore_request", fake_alignscore_request)

    outcome = await alignscore_check_facts(
        llm_task_manager=task_manager,
        context={"relevant_chunks": ["evidence"], "bot_message": "answer"},
        llm=FakeLLMModel(responses=[]),
        config=_config(),
        http_client=client,
    )

    assert outcome == expected


@pytest.mark.asyncio
async def test_alignscore_check_facts_preserves_missing_endpoint(monkeypatch):
    observed_url = None
    client = RecordingHTTPClient()

    async def fake_alignscore_request(url, evidence, response, http_client=None):
        nonlocal observed_url
        observed_url = url
        assert http_client is client
        return 1.0

    task_manager = cast(
        LLMTaskManager,
        SimpleNamespace(
            config=SimpleNamespace(
                rails=SimpleNamespace(
                    config=SimpleNamespace(
                        fact_checking=SimpleNamespace(
                            fallback_to_self_check=False,
                            parameters={},
                        )
                    )
                )
            )
        ),
    )
    monkeypatch.setattr(alignscore_actions, "alignscore_request", fake_alignscore_request)

    outcome = await alignscore_check_facts(
        llm_task_manager=task_manager,
        context={"relevant_chunks": ["evidence"], "bot_message": "answer"},
        llm=FakeLLMModel(responses=[]),
        config=_config(),
        http_client=client,
    )

    assert observed_url is None
    assert outcome == RailOutcome.allow(metadata={"accuracy": 1.0})
