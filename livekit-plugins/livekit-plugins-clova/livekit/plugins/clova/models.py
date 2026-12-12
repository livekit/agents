from typing import Literal

ClovaSttLanguages = Literal["ko-KR", "en-US", "enko", "ja", "zh-CN", "zh-TW"]

ClovaSpeechAPIType = Literal["recognizer/object-storage", "recognizer/url", "recognizer/upload"]

# LanguageCode normalizes "ko", "kor" or "korean" to "ko" and keeps "ja-JP"; CLOVA Speech
# only accepts ko-KR, en-US, enko, ja, zh-cn and zh-tw
clova_languages_mapping = {
    "en": "en-US",
    "ko": "ko-KR",
    "ja-JP": "ja",
    "zh-CN": "zh-cn",
    "zh-TW": "zh-tw",
}
