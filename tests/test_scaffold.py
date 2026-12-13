from pathlib import Path

from eviroute import __version__
from eviroute.config import load_yaml_config
from eviroute.routing import RouterConfig


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def test_package_version_is_defined() -> None:
    assert __version__ == "0.1.0"


def test_base_config_has_the_frozen_agent_topology() -> None:
    config = load_yaml_config(REPOSITORY_ROOT / "configs" / "base.yaml")
    assert config["execution"]["specialist_roles"] == [
        "math",
        "logic",
        "fact",
        "code",
        "summary",
        "memory",
        "critic",
    ]
    assert config["execution"]["executive_role"] == "executive"
    assert config["aggregation"]["bne_solver_enabled"] is False
    assert config["embeddings"]["index"] == "exact_numpy"
    assert config["routing"]["max_roles_per_chunk"] == 2
    assert RouterConfig.from_mapping(config["routing"]).percentile == 75
