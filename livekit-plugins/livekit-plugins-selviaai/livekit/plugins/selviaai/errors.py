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


class SelviaAIException(Exception):
    """The avatar couldn't be started or changed.

    Attributes:
        code: What went wrong, e.g. ``concurrency_limit`` or ``room_join_failed``
            (https://selviaai.com/docs/api/reference/errors). None when we got no answer.
        status_code: The HTTP status of the answer, None when there was none.
    """

    def __init__(
        self, message: str, *, code: str | None = None, status_code: int | None = None
    ) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code
