"""
tests.conftest
==============

Fixtures compartidos para la suite de pruebas de QSPP.

Autor: Diego Eduardo Martinez Cruz
"""

from __future__ import annotations

import pytest
import numpy as np

from qspp.core.robot import (
    Robot,
    Obstaculo,
    crear_enjambre,
    crear_obstaculos_aleatorios,
)


# ---------------------------------------------------------------------------
# Fixtures: Robots
# ---------------------------------------------------------------------------
@pytest.fixture
def robot_basico() -> Robot:
    """Robot con valores por defecto."""
    return Robot(
        robot_id="R-TEST-001",
        posicion=(10.0, 10.0),
        destino=(90.0, 90.0),
        energia=100.0,
    )


@pytest.fixture
def robot_baja_energia() -> Robot:
    """Robot con poca energía."""
    return Robot(
        robot_id="R-TEST-LOW",
        posicion=(5.0, 5.0),
        destino=(95.0, 95.0),
        energia=10.0,
    )


@pytest.fixture
def enjambre_pequeno() -> list[Robot]:
    """Enjambre de 10 robots para tests rápidos."""
    return crear_enjambre(10, seed=42)


@pytest.fixture
def enjambre_mediano() -> list[Robot]:
    """Enjambre de 50 robots."""
    return crear_enjambre(50, seed=42)


@pytest.fixture
def enjambre_grande() -> list[Robot]:
    """Enjambre de 100 robots."""
    return crear_enjambre(100, seed=42)


# ---------------------------------------------------------------------------
# Fixtures: Obstáculos
# ---------------------------------------------------------------------------
@pytest.fixture
def obstaculo_simple() -> Obstaculo:
    """Un obstáculo rectangular simple."""
    return Obstaculo(x_min=40.0, y_min=40.0, x_max=60.0, y_max=60.0)


@pytest.fixture
def obstaculos_pocos() -> list[Obstaculo]:
    """5 obstáculos aleatorios."""
    return crear_obstaculos_aleatorios(5, seed=42)


@pytest.fixture
def obstaculos_muchos() -> list[Obstaculo]:
    """20 obstáculos aleatorios."""
    return crear_obstaculos_aleatorios(20, seed=42)


# ---------------------------------------------------------------------------
# Fixtures: Configuración
# ---------------------------------------------------------------------------
@pytest.fixture
def area_default() -> tuple[float, float]:
    """Área de trabajo por defecto."""
    return (100.0, 100.0)


@pytest.fixture
def seed_fijo() -> int:
    """Semilla fija para reproducibilidad."""
    return 42
