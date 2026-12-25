import sys
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from environment.config import ROOT, load_config
from environment.routing import RoadNetwork

@pytest.fixture(scope="session")
def cfg():
    return load_config()

@pytest.fixture(scope="session")
def net():
    return RoadNetwork(ROOT / "data")
