"""
tests.test_robot
================

Tests unitarios para el módulo core.robot.

Autor: Diego Eduardo Martinez Cruz
"""

from __future__ import annotations

import pytest
import numpy as np

from qspp.core.robot import (
    Robot,
    RobotStatus,
    Obstaculo,
    crear_enjambre,
    crear_obstaculos_aleatorios,
)


# ---------------------------------------------------------------------------
# Robot: Creación y validación
# ---------------------------------------------------------------------------
class TestRobotCreacion:
    """Tests de creación y validación de Robot."""

    def test_creacion_basica(self, robot_basico: Robot) -> None:
        assert robot_basico.robot_id == "R-TEST-001"
        assert robot_basico.posicion == (10.0, 10.0)
        assert robot_basico.destino == (90.0, 90.0)
        assert robot_basico.energia == 100.0
        assert robot_basico.status == RobotStatus.IDLE

    def test_id_autogenerado(self) -> None:
        r = Robot()
        assert r.robot_id.startswith("R-")
        assert len(r.robot_id) == 10  # "R-" + 8 hex chars

    def test_energia_invalida(self) -> None:
        with pytest.raises(ValueError, match="Energía"):
            Robot(energia=150.0)
        with pytest.raises(ValueError, match="Energía"):
            Robot(energia=-10.0)

    def test_velocidad_invalida(self) -> None:
        with pytest.raises(ValueError, match="Velocidad"):
            Robot(velocidad_max=0.0)
        with pytest.raises(ValueError, match="Velocidad"):
            Robot(velocidad_max=-1.0)


# ---------------------------------------------------------------------------
# Robot: Propiedades
# ---------------------------------------------------------------------------
class TestRobotPropiedades:
    """Tests de propiedades calculadas."""

    def test_distancia_a_destino(self, robot_basico: Robot) -> None:
        dist = robot_basico.distancia_a_destino
        esperada = np.hypot(80.0, 80.0)  # (90-10, 90-10)
        assert abs(dist - esperada) < 1e-6

    def test_puede_operar_con_energia(self, robot_basico: Robot) -> None:
        assert robot_basico.puede_operar is True

    def test_no_puede_operar_sin_energia(self) -> None:
        r = Robot(energia=3.0)
        assert r.puede_operar is False

    def test_no_puede_operar_en_error(self, robot_basico: Robot) -> None:
        robot_basico.status = RobotStatus.ERROR
        assert robot_basico.puede_operar is False


# ---------------------------------------------------------------------------
# Robot: Movimiento
# ---------------------------------------------------------------------------
class TestRobotMovimiento:
    """Tests de movimiento y consumo energético."""

    def test_mover_a(self, robot_basico: Robot) -> None:
        robot_basico.mover_a((12.0, 10.0))
        # Se movió 2.0 en X
        assert robot_basico.posicion == (12.0, 10.0)
        assert robot_basico.energia < 100.0
        assert robot_basico.status == RobotStatus.EN_RUTA

    def test_mover_limita_velocidad(self) -> None:
        r = Robot(posicion=(0.0, 0.0), destino=(100.0, 0.0), velocidad_max=2.0)
        r.mover_a((100.0, 0.0))
        # No puede moverse 100 de golpe, solo 2.0
        assert abs(r.posicion[0] - 2.0) < 0.01

    def test_consumir_energia(self, robot_basico: Robot) -> None:
        consumo = robot_basico.consumir_energia(10.0)
        assert consumo > 0
        assert robot_basico.energia < 100.0

    def test_energia_con_carga(self) -> None:
        r1 = Robot(peso_carga=0.0)
        r2 = Robot(peso_carga=50.0)
        c1 = r1.consumir_energia(10.0)
        c2 = r2.consumir_energia(10.0)
        assert c2 > c1  # Más carga = más consumo

    def test_status_sin_energia(self) -> None:
        r = Robot(energia=1.0)
        r.consumir_energia(100.0)
        assert r.status == RobotStatus.SIN_ENERGIA
        assert r.energia == 0.0


# ---------------------------------------------------------------------------
# Robot: Rutas
# ---------------------------------------------------------------------------
class TestRobotRutas:
    """Tests de asignación y ejecución de rutas."""

    def test_asignar_ruta(self, robot_basico: Robot) -> None:
        ruta = [(15.0, 15.0), (50.0, 50.0), (90.0, 90.0)]
        robot_basico.asignar_ruta(ruta)
        assert len(robot_basico.ruta) == 3
        assert robot_basico.status == RobotStatus.EN_RUTA

    def test_ejecutar_paso(self, robot_basico: Robot) -> None:
        ruta = [(11.0, 10.0), (12.0, 10.0)]
        robot_basico.asignar_ruta(ruta)
        result = robot_basico.ejecutar_paso()
        assert result is True

    def test_ejecutar_ruta_completa(self) -> None:
        r = Robot(posicion=(0.0, 0.0), destino=(3.0, 0.0), velocidad_max=5.0)
        r.asignar_ruta([(1.0, 0.0), (2.0, 0.0), (3.0, 0.0)])
        pasos = 0
        while r.ejecutar_paso():
            pasos += 1
        assert pasos == 3

    def test_reset(self, robot_basico: Robot) -> None:
        robot_basico.asignar_ruta([(50.0, 50.0)])
        robot_basico.reset()
        assert robot_basico.status == RobotStatus.IDLE
        assert robot_basico.ruta == []


# ---------------------------------------------------------------------------
# Obstáculo
# ---------------------------------------------------------------------------
class TestObstaculo:
    """Tests para Obstaculo."""

    def test_contiene_punto_dentro(self, obstaculo_simple: Obstaculo) -> None:
        assert obstaculo_simple.contiene_punto((50.0, 50.0)) is True

    def test_contiene_punto_fuera(self, obstaculo_simple: Obstaculo) -> None:
        assert obstaculo_simple.contiene_punto((10.0, 10.0)) is False

    def test_contiene_punto_borde(self, obstaculo_simple: Obstaculo) -> None:
        assert obstaculo_simple.contiene_punto((40.0, 40.0)) is True

    def test_intersecta_segmento(self, obstaculo_simple: Obstaculo) -> None:
        assert obstaculo_simple.intersecta_segmento((0.0, 0.0), (100.0, 100.0)) is True
        assert obstaculo_simple.intersecta_segmento((0.0, 0.0), (10.0, 10.0)) is False

    def test_centro(self, obstaculo_simple: Obstaculo) -> None:
        assert obstaculo_simple.centro == (50.0, 50.0)

    def test_area(self, obstaculo_simple: Obstaculo) -> None:
        assert obstaculo_simple.area == 400.0  # 20 * 20

    def test_frozen(self, obstaculo_simple: Obstaculo) -> None:
        with pytest.raises(AttributeError):
            obstaculo_simple.x_min = 0.0  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Fábricas
# ---------------------------------------------------------------------------
class TestFabricas:
    """Tests para funciones de fábrica."""

    def test_crear_enjambre_tamano(self) -> None:
        robots = crear_enjambre(50, seed=42)
        assert len(robots) == 50

    def test_crear_enjambre_reproducible(self) -> None:
        r1 = crear_enjambre(10, seed=42)
        r2 = crear_enjambre(10, seed=42)
        for a, b in zip(r1, r2):
            assert a.posicion == b.posicion
            assert a.destino == b.destino

    def test_crear_enjambre_rango_energia(self) -> None:
        robots = crear_enjambre(100, energia_rango=(70.0, 90.0), seed=42)
        for r in robots:
            assert 70.0 <= r.energia <= 90.0

    def test_crear_enjambre_dentro_area(self) -> None:
        area = (50.0, 50.0)
        robots = crear_enjambre(50, area=area, seed=42)
        for r in robots:
            assert 0 <= r.posicion[0] <= area[0]
            assert 0 <= r.posicion[1] <= area[1]

    def test_crear_obstaculos(self) -> None:
        obs = crear_obstaculos_aleatorios(10, seed=42)
        assert len(obs) == 10
        for ob in obs:
            assert ob.x_max > ob.x_min
            assert ob.y_max > ob.y_min

    def test_crear_obstaculos_reproducible(self) -> None:
        o1 = crear_obstaculos_aleatorios(5, seed=42)
        o2 = crear_obstaculos_aleatorios(5, seed=42)
        for a, b in zip(o1, o2):
            assert a == b
