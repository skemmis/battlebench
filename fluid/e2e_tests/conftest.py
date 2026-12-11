"""Pytest configuration, custom markers, and clean fixtures for fluid/e2e_tests."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

E2E_DIR = Path(__file__).resolve().parent
FLUID_DIR = E2E_DIR.parent
REPO_ROOT = FLUID_DIR.parent
FLUID_RL_DIR = FLUID_DIR / "rl"

for _p in (str(FLUID_RL_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "tier1: Tier 1 isolated happy-path feature coverage")
    config.addinivalue_line("markers", "tier2: Tier 2 boundary, edge, and corner cases")
    config.addinivalue_line("markers", "tier3: Tier 3 cross-feature integration combinations")
    config.addinivalue_line("markers", "tier4: Tier 4 real-world end-to-end application scenarios")
    config.addinivalue_line("markers", "selfcheck: Harness self-test and fault-injection suite")
    config.addinivalue_line("markers", "area(code): Feature area code (A..G)")
    config.addinivalue_line("markers", "feature(*ids): Covered PROJECT.md feature IDs (F1..F25)")


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def fluid_dir() -> Path:
    return FLUID_DIR


@pytest.fixture(scope="session")
def fluid_rl_dir() -> Path:
    return FLUID_RL_DIR


@pytest.fixture(scope="session")
def fluid_trained_dir() -> Path:
    return FLUID_DIR / "trained"


@pytest.fixture(scope="session")
def organisms_json() -> list[dict]:
    p = FLUID_RL_DIR / "organisms.json"
    return json.loads(p.read_text(encoding="utf-8"))
