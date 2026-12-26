import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

REFERENCE = Path(os.environ.get("PIXRENDERER_REFERENCE", "/tmp/pixrenderer-ref"))


@pytest.fixture(scope="session")
def upstream():
    pytest.importorskip("torch")
    if not (REFERENCE / "pixrenderer").is_dir():
        pytest.skip("set PIXRENDERER_REFERENCE to a checkout of Enderfga/PixRenderer")
    sys.path.insert(0, str(REFERENCE))
    import pixrenderer

    return pixrenderer
