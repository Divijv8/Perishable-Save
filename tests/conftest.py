import pytest

from perishable_save.config import load_config
from perishable_save.data_gen import generate_world
from perishable_save.policy import make_policy
from perishable_save.sim import simulate


@pytest.fixture(scope="session")
def cfg():
    # 60 days keeps tests fast while covering several order/expiry cycles.
    return load_config().model_copy(update={"n_days": 60})


@pytest.fixture(scope="session")
def world(cfg):
    return generate_world(cfg)


@pytest.fixture(scope="session")
def result(cfg, world):
    return simulate(world, make_policy("p0", cfg))
