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

"""Shared window budgets and verified text slices for token-based classifiers."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tokenizers import Tokenizer


class WindowLimitExceeded(ValueError):
    """The configured windows cannot cover the entire text."""


def default_overlap(capacity: int) -> int:
    return min(32, capacity // 4)


def check_window_budget(required: int, limit: int) -> None:
    if required > limit:
        raise WindowLimitExceeded(
            f"Text exceeds max_windows={limit}. "
            f"It requires {required} windows. Shorten the text or increase the window budget."
        )


def check_window_count(length: int, capacity: int, stride: int, max_windows: int) -> int:
    """Use the HF convention that stride counts repeated content tokens."""
    if not 0 <= stride < capacity:
        raise ValueError("Classifier stride must be non-negative and smaller than the window's content token capacity.")
    step = capacity - stride
    count = 1 + max(0, (length - capacity + step - 1) // step)
    check_window_budget(count, max_windows)
    return count


def text_windows(
    text: str, tokenizer: "Tokenizer", max_length: int, max_windows: int, stride: int | None = None
) -> list[str]:
    """Verify every original-text slice before dispatch to a classifier that re-tokenizes it."""
    capacity = max_length - tokenizer.num_special_tokens_to_add(False)
    if capacity <= 0:
        raise ValueError("Classifier window limit must exceed the tokenizer's special-token count.")
    if stride is None:
        stride = default_overlap(capacity)

    encoded = tokenizer.encode(text, add_special_tokens=False)
    if check_window_count(len(encoded), capacity, stride, max_windows) == 1:
        return [text]

    ids, offsets, words = encoded.ids, encoded.offsets, encoded.word_ids
    windows = []
    start = 0
    while start < len(ids):
        check_window_budget(len(windows) + 1, max_windows)
        end = min(start + capacity, len(ids))
        # A character may span multiple byte-level tokens.
        while end < len(ids) and end > start and offsets[end][0] < offsets[end - 1][1]:
            end -= 1
        if end <= start + stride:
            raise WindowLimitExceeded("Cannot fit a complete character within the classifier window and overlap.")
        # Cut after the preceding token so whitespace and normalized characters
        # are preserved, including between adjacent non-overlapping windows.
        left = offsets[start - 1][1] if start else 0
        right = offsets[end - 1][1] if end < len(ids) else len(text)
        window = text[left:right]
        # Subword boundaries and byte-level tokenizers can change IDs when a
        # substring is encoded independently. Never send an unverified prefix.
        if tokenizer.encode(window, add_special_tokens=False).ids != ids[start:end]:
            raise WindowLimitExceeded("Cannot preserve the input token sequence across classifier windows.")
        windows.append(window)
        if end == len(ids):
            break
        # Extend overlap to the start of a split word when we can still advance.
        next_start = end - stride
        while stride and next_start > start and words[next_start] == words[next_start - 1]:
            next_start -= 1
        start = next_start if next_start > start else end - stride
    return windows
