import pytest

from voa_core.config import CONFIG_DIR, load_experiment, load_lab


@pytest.fixture(scope="session")
def lab():
    return load_lab(CONFIG_DIR / "lab.yaml")


@pytest.fixture(scope="session")
def exp():
    return load_experiment(CONFIG_DIR / "experiments" / "base.yaml")
