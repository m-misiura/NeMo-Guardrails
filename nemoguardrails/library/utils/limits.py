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

"""Map known rail input limits to a blocking outcome."""

from collections.abc import Awaitable, Callable
from functools import wraps
from typing import Any, ParamSpec

from nemoguardrails.actions.rail_outcome import RailOutcome
from nemoguardrails.exceptions import PromptTooLongError
from nemoguardrails.library.utils.windowing import WindowLimitExceeded

_P = ParamSpec("_P")


def capacity_exceeded(reason: str, **metadata: Any) -> RailOutcome:
    """Report a verified limit without including the checked text."""
    return RailOutcome.block(
        reason=reason,
        metadata={
            **metadata,
            "code": "capacity_exceeded",
            "refusal_message": "The text is too long to check. Please shorten it and try again.",
        },
    )


def block_oversized_input(**metadata: Any):
    """Block confirmed size overruns, preserving each flow's required metadata."""

    def decorate(action: Callable[_P, Awaitable[RailOutcome]]) -> Callable[_P, Awaitable[RailOutcome]]:
        @wraps(action)
        async def check(*args: _P.args, **kwargs: _P.kwargs) -> RailOutcome:
            try:
                return await action(*args, **kwargs)
            except WindowLimitExceeded as exc:
                return capacity_exceeded(str(exc), **metadata)
            except PromptTooLongError as exc:
                return capacity_exceeded(
                    f"The rendered prompt requires {exc.actual_length} characters, exceeding max_length={exc.max_length}. "
                    "Shorten the text or adjust the prompt.",
                    **metadata,
                )

        return check

    return decorate
