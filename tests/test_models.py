
import pytest
import numpy as np

from pathlib import Path
from PIL import Image

from src.model_manager import ModelManager


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def manager():

    return ModelManager()


@pytest.fixture(scope="module")
def sample():

    folder = ROOT / "v3_reference/verification"

    files = [
        p for p in folder.iterdir()
        if p.suffix.lower() in {
            ".png", ".jpg", ".jpeg"
        }
    ]

    assert files, "No verification images"

    with Image.open(files[0]) as im:

        return np.array(im.convert("RGB"))


@pytest.mark.parametrize(
    "version,expected_features",
    [("V3", 976), ("V6", 1001)]
)
def test_feature_mask(
    manager,
    version,
    expected_features
):

    model = manager.get_model(version)

    assert model.mask.shape == (2000,)

    assert int(model.mask.sum()) == expected_features


@pytest.mark.parametrize(
    "version",
    ["V3", "V6"]
)
def test_prediction(manager, sample, version):

    result = manager.predict(
        sample,
        version
    )

    assert result["grade"] in range(5)

    assert len(result["scores"]) == 5

    assert np.isfinite(result["scores"]).all()

    assert result["processed"].shape == (
        224, 224, 3
    )

    assert result["inference_seconds"] >= 0


@pytest.mark.parametrize(
    "version",
    ["V3", "V6"]
)
def test_repeatability(manager, sample, version):

    first = manager.predict(sample, version)

    second = manager.predict(sample, version)

    assert first["grade"] == second["grade"]

    np.testing.assert_allclose(
        first["scores"],
        second["scores"],
        rtol=1e-4,
        atol=1e-5
    )


def test_dual_model_comparison(manager, sample):

    result = manager.compare(sample)

    assert set(result.keys()) == {
        "V3", "V6"
    }

    assert result["V3"]["version"] == "V3"

    assert result["V6"]["version"] == "V6"


def test_model_reuse(manager):

    first = manager.get_model("V6")

    second = manager.get_model("V6")

    assert first is second


def test_invalid_model(manager):

    with pytest.raises(ValueError):

        manager.get_model("INVALID")
