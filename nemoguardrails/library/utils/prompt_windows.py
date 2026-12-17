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

"""Render and validate independent windows for input and output safety judges."""

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from nemoguardrails.exceptions import PromptTooLongError
from nemoguardrails.library.utils.windowing import check_window_count, default_overlap

if TYPE_CHECKING:
    from nemoguardrails.llm.taskmanager import LLMTaskManager
    from nemoguardrails.llm.types import Task
    from nemoguardrails.types import LLMResponse


def render_prompt_windows(manager: "LLMTaskManager", task: "str | Task", context: dict) -> list[str | list[dict]]:
    """Split only the judged field and validate all rendered windows before inference."""
    try:
        return [manager.render_task_prompt(task=task, context=context)]
    except PromptTooLongError as exc:
        from nemoguardrails.llm.prompts import get_prompt

        limit = get_prompt(manager.config, task).max_windows
        field = "bot_response" if "bot_response" in context else "user_input"
        text = context[field]
        if limit == 1 or not isinstance(text, str):
            raise
        # Reserve the instructions and chat separators measured by the renderer.
        capacity = len(text) + exc.max_length - exc.actual_length
        if capacity <= 0:
            raise
        overlap = default_overlap(capacity)
        count = check_window_count(len(text), capacity, overlap, limit)
        prompts = []
        for index in range(count):
            start = index * (capacity - overlap)
            window = text[start : start + capacity]
            prompt = manager.render_task_prompt(task=task, context={**context, field: window})
            contents = [prompt] if isinstance(prompt, str) else [message["content"] for message in prompt]
            if not any(isinstance(content, str) and window in content for content in contents):
                raise
            prompts.append(prompt)
        return prompts


def parse_judge_verdict(response: "LLMResponse", parser: Callable[[str], Any], *, windowed: bool) -> Any:
    """Require a complete, explicit decision for every part of a split prompt."""
    if not windowed:
        return parser(response.content)
    if not response.content or not response.content.strip() or response.finish_reason not in (None, "stop"):
        raise ValueError("Incomplete safety verdict for a prompt window.")
    try:
        result = parser(response.content)
    except (ValueError, TypeError, KeyError, IndexError):
        raise ValueError("Invalid safety verdict for a prompt window.") from None
    if not isinstance(result, (list, tuple)) or not result or not isinstance(result[0], bool):
        raise ValueError("Invalid safety verdict for a prompt window.")
    return result
