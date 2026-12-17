# SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""Test for InternalEvent handling in topic_safety_check_input action."""

import pytest

from nemoguardrails import RailsConfig
from nemoguardrails.colang.v2_x.runtime.flows import InternalEvent
from nemoguardrails.library.topic_safety.actions import TOPIC_SAFETY_OUTPUT_RESTRICTION, topic_safety_check_input
from nemoguardrails.llm.cache.lfu import LFUCache
from nemoguardrails.llm.taskmanager import LLMTaskManager
from nemoguardrails.testing.fake_model import FakeLLMModel


@pytest.mark.asyncio
async def test_topic_safety_check_input_with_internal_events():
    """Test that topic_safety_check_input can handle InternalEvent objects without failing.

    This test would fail before the fix with:
    TypeError: 'InternalEvent' object is not subscriptable
    """
    reply = "I'm doing well, thank you!"
    internal_events = [
        InternalEvent(
            name="UtteranceUserActionFinished",
            arguments={"final_transcript": "Hello, how are you?"},
        ),
        InternalEvent(
            name="StartUtteranceBotAction",
            arguments={"script": reply},
        ),
    ]

    task = "topic_safety_check_input $model=topic_control"
    system = TOPIC_SAFETY_OUTPUT_RESTRICTION
    limit = len(f"{system}\n{reply}\nHello there\n")
    config = RailsConfig.from_content(config={"prompts": [{"task": task, "content": system, "max_length": limit}]})
    judge = FakeLLMModel(responses=["on-topic"])
    manager = LLMTaskManager(config)
    cache = LFUCache(maxsize=1)

    async def check(text):
        return await topic_safety_check_input(
            llms={"topic_control": judge},
            llm_task_manager=manager,
            model_name="topic_control",
            user_message=text,
            events=internal_events,
            model_caches={"topic_control": cache},
        )

    assert not (await check("Hello there")).is_blocked
    assert cache.size() == 1
    # The extra space exceeds the budget but normalizes to the same cache key.
    blocked = await check("Hello  there")
    assert blocked.is_blocked and blocked.metadata["code"] == "capacity_exceeded"
    assert judge.inference_count == 1
