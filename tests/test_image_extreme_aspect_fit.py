import pytest

from livekit.agents.utils.images import image
from livekit.agents.utils.images.image import EncodeOptions, ResizeOptions

pytestmark = [pytest.mark.unit, pytest.mark.concurrent]


@pytest.mark.parametrize("source_size, fitted_size", [((1000, 1), (10, 1)), ((1, 1000), (1, 10))])
@pytest.mark.parametrize("strategy", ["center_aspect_fit", "scale_aspect_fit"])
def test_extreme_aspect_fit_preserves_minimum_pixel(source_size, fitted_size, strategy) -> None:
    pil = pytest.importorskip("PIL.Image")
    image.import_pil()
    source = pil.new("RGB", source_size, "white")
    options = EncodeOptions(
        resize_options=ResizeOptions(width=10, height=10, strategy=strategy)
    )
    result = image._resize_image(source, options)
    if strategy == "scale_aspect_fit":
        assert result.size == fitted_size
    else:
        assert result.size == (10, 10)
        assert result.getbbox() is not None
        bbox = result.getbbox()
        assert (bbox[2] - bbox[0], bbox[3] - bbox[1]) == fitted_size
