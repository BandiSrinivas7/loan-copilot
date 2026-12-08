import os
import tempfile

# isolate test artifacts from real ones; must happen before app imports
os.environ["ARTIFACTS_DIR"] = tempfile.mkdtemp()
os.environ.pop("LLM_BASE_URL", None)
for _name in ("APP_API_KEYS", "APP_ENV"):
    os.environ.pop(_name, None)
os.environ["RATE_LIMIT_PER_MIN"] = "100000"
os.environ.pop("USE_MLFLOW", None)

import pytest  # noqa: E402

from data import samples  # noqa: E402
from pipeline import run  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def setup():
    samples.build()
    assert run.run("bank_docs", trials=3)["promoted"]
    assert run.run("loan_default", demo=True, rows=12000, trials=2)["promoted"]  # stand-in data, see README


@pytest.fixture()
def client():
    from fastapi.testclient import TestClient

    from app.api import app
    return TestClient(app)
