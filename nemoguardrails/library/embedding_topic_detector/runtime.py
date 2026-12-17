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

"""Configuration-scoped preparation and per-model worker queues."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np

from nemoguardrails.embeddings.providers.base import EmbeddingModel
from nemoguardrails.embeddings.providers.registry import EmbeddingProviderRegistry
from nemoguardrails.library.embedding_topic_detector.matching import (
    ALGORITHMS,
    Matcher,
    MatchResult,
    normalized_vectors,
)
from nemoguardrails.library.utils.windowing import WindowLimitExceeded, text_windows

if TYPE_CHECKING:
    from tokenizers import Tokenizer

    from nemoguardrails.library.embedding_topic_detector.rail_config import EmbeddingTopicDetector


@dataclass(frozen=True)
class PreparedTopic:
    matcher: Matcher
    dimension: int


@dataclass
class SharedEmbeddingModel:
    model: EmbeddingModel | None = None
    # Workers start on first submission; waiting checks occupy only queue slots.
    executor: ThreadPoolExecutor = field(
        default_factory=lambda: ThreadPoolExecutor(max_workers=1, thread_name_prefix="embedding-topic"), repr=False
    )

    @cached_property
    def windowing(self) -> tuple["Tokenizer", int] | None:
        """Copy the loaded tokenizer once, leaving the provider's inference settings intact."""
        backend = getattr(self.model, "model", None)
        if self.model is None or backend is None:
            return None
        from tokenizers import Tokenizer

        if self.model.engine_name == "FastEmbed":
            tokenizer = getattr(backend.model, "tokenizer", None)
            limit = (getattr(tokenizer, "truncation", None) or {}).get("max_length")
        else:
            if getattr(backend, "default_prompt_name", None):
                return None
            tokenizer = getattr(getattr(backend, "tokenizer", None), "backend_tokenizer", None)
            limit = getattr(backend, "max_seq_length", None)
        if not isinstance(tokenizer, Tokenizer) or not isinstance(limit, int) or limit <= 0:
            return None
        copy = Tokenizer.from_str(tokenizer.to_str())
        copy.no_padding()
        copy.no_truncation()
        return copy, limit


@dataclass
class TopicRuntime:
    embedding: SharedEmbeddingModel = field(default_factory=SharedEmbeddingModel)
    prepared: PreparedTopic | None = None

    def __deepcopy__(self, memo: dict) -> "TopicRuntime":
        # IORails copies config for synchronous calls. Share preparation and its
        # worker queue rather than copying model clients or thread primitives.
        return self

    def match(self, settings: "EmbeddingTopicDetector", text: str) -> MatchResult:
        if self.embedding.model is None:
            provider = EmbeddingProviderRegistry().get(settings.embedding_engine)
            self.embedding.model = provider(embedding_model=settings.embedding_model)
        model = self.embedding.model
        windowing = self.embedding.windowing
        windows = text_windows(text, *windowing, settings.max_windows) if windowing else [text]
        if self.prepared is None:
            if windowing:
                tokenizer, limit = windowing
                if any(len(tokenizer.encode(text).ids) > limit for _, group in settings.examples for text in group):
                    raise WindowLimitExceeded("Shorten the topic example to fit the embedding model.")
            self.prepared = self._prepare(settings, model)
        prepared = self.prepared
        results = []
        for start in range(0, len(windows), settings.batch_size):
            batch = windows[start : start + settings.batch_size]
            for query in normalized_vectors(model.encode(batch), len(batch), prepared.dimension):
                result = prepared.matcher.match(query, settings.threshold)
                if not isinstance(result, MatchResult):
                    raise TypeError("Embedding algorithms must return MatchResult.")
                results.append(result)
        select = min if settings.mode == "allowlist" else max
        return select(results, key=lambda result: result.score)

    @staticmethod
    def _prepare(settings: "EmbeddingTopicDetector", model: EmbeddingModel) -> PreparedTopic:
        texts = [text for _, group in settings.examples for text in group]
        topics = tuple(topic for topic, group in settings.examples for _ in group)
        vectors = []
        for start in range(0, len(texts), settings.batch_size):
            batch = texts[start : start + settings.batch_size]
            encoded = model.encode(batch)
            # Validate each batch before combining; missing rows must not shift labels.
            dimension = vectors[0].shape[1] if vectors else None
            vectors.append(normalized_vectors(encoded, len(batch), dimension))
        matrix = np.concatenate(vectors)
        matrix.setflags(write=False)
        matcher = ALGORITHMS[settings.algorithm](matrix, topics)
        return PreparedTopic(matcher, matrix.shape[1])
