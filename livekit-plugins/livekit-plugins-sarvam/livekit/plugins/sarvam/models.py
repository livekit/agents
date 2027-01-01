# Copyright 2025 LiveKit, Inc.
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

from typing import Literal

# Sarvam TTS specific models and speakers
SarvamTTSModels = Literal["bulbul:v3", "bulbul:v4-flash"]
SarvamTTSOutputAudioBitrate = Literal["32k", "64k", "96k", "128k", "192k"]

# Supported languages in BCP-47 format. The IN22 languages are bulbul:v4-flash only and
# additionally require the `enable_in22_languages` flag on the subscription.
SarvamTTSLanguages = Literal[
    "as-IN",  # Assamese (IN22)
    "bn-IN",  # Bengali
    "brx-IN",  # Bodo (IN22)
    "doi-IN",  # Dogri (IN22)
    "en-IN",  # English (India)
    "gu-IN",  # Gujarati
    "hi-IN",  # Hindi
    "kn-IN",  # Kannada
    "kok-IN",  # Konkani (IN22)
    "ks-IN",  # Kashmiri (IN22)
    "mai-IN",  # Maithili (IN22)
    "ml-IN",  # Malayalam
    "mni-IN",  # Manipuri (IN22)
    "mr-IN",  # Marathi
    "ne-IN",  # Nepali (IN22)
    "od-IN",  # Odia
    "pa-IN",  # Punjabi
    "sa-IN",  # Sanskrit (IN22)
    "sat-IN",  # Santali (IN22)
    "sd-IN",  # Sindhi (IN22)
    "ta-IN",  # Tamil
    "te-IN",  # Telugu
    "ur-IN",  # Urdu (IN22)
]

SarvamTTSSpeakers = Literal[
    # bulbul:v3 Customer Care
    "shubh",
    "ritu",
    "rahul",
    "pooja",
    "simran",
    "kavya",
    "amit",
    "ratan",
    "rohan",
    "dev",
    "ishita",
    "shreya",
    "manan",
    "sumit",
    "priya",
    # bulbul:v3 Content Creation
    "aditya",
    "kabir",
    "neha",
    "varun",
    "roopa",
    "aayan",
    "ashutosh",
    "advait",
    # bulbul:v3
    "suhani",
    "rupali",
    "tanya",
    "shruti",
    "kavitha",
    "anand",
    "tarun",
    "sunny",
    "mani",
    "gokul",
    "vijay",
    "mohit",
    "rehan",
    "soham",
]

# Model-Speaker compatibility mapping. bulbul:v4-flash is left out on purpose: Sarvam adds
# and renames its voices between plugin releases, so the API validates them instead.
MODEL_SPEAKER_COMPATIBILITY = {
    "bulbul:v3": {
        "female": [
            "ritu",
            "pooja",
            "simran",
            "kavya",
            "ishita",
            "shreya",
            "priya",
            "neha",
            "roopa",
            "suhani",
            "rupali",
            "tanya",
            "shruti",
            "kavitha",
        ],
        "male": [
            "shubh",
            "rahul",
            "amit",
            "ratan",
            "rohan",
            "dev",
            "manan",
            "sumit",
            "aditya",
            "kabir",
            "varun",
            "aayan",
            "ashutosh",
            "advait",
            "anand",
            "tarun",
            "sunny",
            "mani",
            "gokul",
            "vijay",
            "mohit",
            "rehan",
            "soham",
        ],
        "all": [
            "shubh",
            "ritu",
            "rahul",
            "pooja",
            "simran",
            "kavya",
            "amit",
            "ratan",
            "rohan",
            "dev",
            "ishita",
            "shreya",
            "manan",
            "sumit",
            "priya",
            "aditya",
            "kabir",
            "neha",
            "varun",
            "roopa",
            "aayan",
            "ashutosh",
            "advait",
            "suhani",
            "rupali",
            "tanya",
            "shruti",
            "kavitha",
            "anand",
            "tarun",
            "sunny",
            "mani",
            "gokul",
            "vijay",
            "mohit",
            "rehan",
            "soham",
        ],
    },
}
