from collections.abc import Iterator
from unittest.mock import MagicMock, patch

import pytest

from livekit.plugins.turn_detector.models import HG_MODEL
from livekit.plugins.turn_detector.multilingual import _EUORunnerMultilingual

pytestmark = pytest.mark.unit


@pytest.fixture
def load_tokenizer() -> Iterator[MagicMock]:
    transformers = MagicMock()
    with (
        patch.dict("sys.modules", transformers=transformers, onnxruntime=MagicMock()),
        patch("huggingface_hub.hf_hub_download", return_value="/snapshot/onnx/model_q8.onnx"),
    ):
        yield transformers.AutoTokenizer.from_pretrained


def test_initialize_loads_tokenizer_from_cached_snapshot(load_tokenizer: MagicMock) -> None:
    _EUORunnerMultilingual().initialize()

    load_tokenizer.assert_called_once_with(
        "/snapshot", local_files_only=True, truncation_side="left"
    )


def test_download_files_fetches_tokenizer_from_hub(load_tokenizer: MagicMock) -> None:
    _EUORunnerMultilingual._download_files()

    load_tokenizer.assert_called_once_with(
        HG_MODEL, revision=_EUORunnerMultilingual.model_revision()
    )


def test_initialize_preserves_tokenizer_error(
    load_tokenizer: MagicMock, caplog: pytest.LogCaptureFixture
) -> None:
    error = ConnectionError("connection refused")
    load_tokenizer.side_effect = error
    with pytest.raises(RuntimeError) as exc:
        _EUORunnerMultilingual().initialize()

    assert exc.value.__cause__ is error
    assert "connection refused" in caplog.text
    assert "model is missing" not in caplog.text
