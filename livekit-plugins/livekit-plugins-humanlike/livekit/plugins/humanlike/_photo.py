# Copyright 2026 LiveKit, Inc.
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

from urllib.parse import urlsplit

from .api import HumanlikeException

PHOTO_MODEL = "humanlike/homo-1"


def photo_url(value: str) -> str:
    try:
        parsed = urlsplit(value)
        if (
            len(value) <= 2048
            and value.startswith("https://")
            and parsed.hostname
            and parsed.username is None
            and parsed.path.startswith("/")
            and not parsed.fragment
            and not any(c.isspace() for c in value)
            and "\\" not in value
        ):
            return value
    except (ValueError, TypeError, AttributeError):
        pass
    raise HumanlikeException("image_url must be an HTTPS photo URL without embedded credentials")
