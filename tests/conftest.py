import pytest

from afsa.config import task_spec
from afsa.data import toy
from afsa.data.splits import make_splits
from afsa.llm.mock import MockLLM


@pytest.fixture(scope="session")
def spec():
    return task_spec("toy")


@pytest.fixture(scope="session")
def splits(spec):
    train, test = toy.generate(600, 200, seed=0)
    return make_splits(train, test, spec.labels, pool_size=90, val_size=120, test_size=150, seed=0)


@pytest.fixture()
def llm():
    return MockLLM()
