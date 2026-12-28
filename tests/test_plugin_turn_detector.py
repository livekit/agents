from collections.abc import Iterator
from types import ModuleType
from unittest.mock import MagicMock, patch

import pytest

from livekit import plugins
from livekit.agents import Plugin
from livekit.agents.inference_runner import _InferenceRunner

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def detector() -> ModuleType:
    # Importing the plugin registers runners that would start in unrelated worker tests.
    with (
        patch.dict("sys.modules"),
        patch.dict(vars(plugins)),
        patch.object(Plugin, "register_plugin"),
        patch.object(_InferenceRunner, "register_runner"),
    ):
        from livekit.plugins.turn_detector import multilingual

    return multilingual


@pytest.fixture
def download() -> Iterator[MagicMock]:
    with patch("huggingface_hub.hf_hub_download", return_value="/hub/onnx/model_q8.onnx") as mock:
        yield mock


@pytest.fixture
def transformers(download: MagicMock) -> Iterator[MagicMock]:
    module = MagicMock()
    with (
        patch.dict(
            "sys.modules",
            {
                "transformers": module,
                "transformers.utils.hub": module.utils.hub,
                "onnxruntime": MagicMock(),
            },
        ),
    ):
        yield module


@pytest.mark.parametrize("cache", ["/hub", "/transformers"])
def test_initialize_uses_tokenizer_cache(
    detector: ModuleType, transformers: MagicMock, cache: str
) -> None:
    runner = detector._EUORunnerMultilingual()
    cached_file = transformers.utils.hub.cached_file
    cached_file.return_value = f"{cache}/tokenizer_config.json"
    runner.initialize()

    cached_file.assert_called_once_with(
        "livekit/turn-detector",
        "tokenizer_config.json",
        revision=runner.model_revision(),
        local_files_only=True,
    )
    transformers.AutoTokenizer.from_pretrained.assert_called_once_with(
        cache, local_files_only=True, truncation_side="left"
    )


def test_download_files_fetches_tokenizer_from_hub(
    detector: ModuleType, transformers: MagicMock
) -> None:
    runner = detector._EUORunnerMultilingual
    runner._download_files()

    transformers.AutoTokenizer.from_pretrained.assert_called_once_with(
        "livekit/turn-detector", revision=runner.model_revision()
    )


@pytest.mark.parametrize("source", ["onnx", "tokenizer"])
def test_initialize_chains_errors_without_logging_twice(
    detector: ModuleType,
    transformers: MagicMock,
    download: MagicMock,
    caplog: pytest.LogCaptureFixture,
    source: str,
) -> None:
    error = ConnectionError("connection refused")
    transformers.utils.hub.cached_file.return_value = "/cache/tokenizer_config.json"
    if source == "onnx":
        download.side_effect = error
    else:
        transformers.AutoTokenizer.from_pretrained.side_effect = error
    with pytest.raises(RuntimeError, match="download-files") as exc:
        detector._EUORunnerMultilingual().initialize()

    assert exc.value.__cause__ is error
    assert not caplog.records
