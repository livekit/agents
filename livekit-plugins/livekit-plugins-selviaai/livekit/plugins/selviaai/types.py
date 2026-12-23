# Copyright 2026 Selvia AI Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

from typing import Literal, get_args

Expression = Literal[
    "warmth",
    "welcome",
    "enthusiasm",
    "playful",
    "curiosity",
    "question",
    "surprise",
    "confidence",
    "authority",
    "thoughtful",
    "thinking",
    "reflective",
    "concern",
    "apology",
    "discomfort",
    "decline",
]
"""An expression the avatar can show."""

EXPRESSIONS: tuple[Expression, ...] = get_args(Expression)
"""Every expression the avatar can show."""
