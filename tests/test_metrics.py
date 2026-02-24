"""
tests.test_metrics
==================

Tests para el módulo analysis.metrics.

Autor: Diego Eduardo Martinez Cruz
"""

from __future__ import annotations

import pytest

from qspp.core.robot import Robot, Obstaculo, crear_enjambre, crear_obstaculos_aleatorios
from qspp.analysis.metrics import (
    CalculadorMetricas,
    MetricasEnjambre,
    MetricasRuta,
)


class TestMetricasRuta:
    """Tests de métricas individuales por robot."""

    def test_metricas_ruta_simple(self, robot_basico: Robot) -> None:
        calc = CalculadorMetricas(obstaculos=[])
        ruta = [robot_basico.posicion, robot_basico.destino]
        m = calc.calcular_metricas_robot(robot_basico, ruta, metodo="astar")
        assert isinstance(m, MetricasRuta)
        assert m.distancia_total > 0
        assert m.ratio_eficiencia == pytest.approx(1.0, abs=0.01)

    def test_metricas_ruta_con_desvio(self, robot_basico: Robot) -> None:
        calc = CalculadorMetricas(obstaculos=[])
        ruta = [
            robot_basico.posicion,
            (50.0, 10.0),  # Desvío
            (50.0, 90.0),
            robot_basico.destino,
        ]
        m = calc.calcular_metricas_robot(robot_basico, ruta)
        assert m.ratio_eficiencia < 1.0  # Desvío = menos eficiente

    def test_metricas_energia(self) -> None:
        robot = Robot(posicion=(0.0, 0.0), destino=(10.0, 0.0), energia=100.0)
        calc = CalculadorMetricas(obstaculos=[])
        ruta = [(0.0, 0.0), (10.0, 0.0)]
        m = calc.calcular_metricas_robot(robot, ruta)
        assert m.energia_consumida > 0
        assert m.energia_restante < 100.0

    def test_metricas_colision_detectada(self, obstaculo_simple: Obstaculo) -> None:
        robot = Robot(posicion=(0.0, 0.0), destino=(100.0, 100.0))
        calc = CalculadorMetricas(obstaculos=[obstaculo_simple])
        ruta = [(0.0, 0.0), (100.0, 100.0)]  # Cruza el obstáculo
        m = calc.calcular_metricas_robot(robot, ruta)
        assert m.colisiones_obstaculos > 0


class TestMetricasEnjambre:
    """Tests de métricas agregadas del enjambre."""

    def test_metricas_enjambre(self, enjambre_pequeno: list[Robot]) -> None:
        obs = crear_obstaculos_aleatorios(5, seed=42)
        calc = CalculadorMetricas(obstaculos=obs)
        rutas = {r.robot_id: [r.posicion, r.destino] for r in enjambre_pequeno}
        metodos = {r.robot_id: "astar" for r in enjambre_pequeno}
        m = calc.calcular_metricas_enjambre(enjambre_pequeno, rutas, metodos)
        assert isinstance(m, MetricasEnjambre)
        assert m.n_robots == 10
        assert m.distancia_total > 0

    def test_tabla_resumen(self, enjambre_pequeno: list[Robot]) -> None:
        calc = CalculadorMetricas(obstaculos=[])
        rutas = {r.robot_id: [r.posicion, r.destino] for r in enjambre_pequeno}
        metodos = {r.robot_id: "astar" for r in enjambre_pequeno}
        m = calc.calcular_metricas_enjambre(enjambre_pequeno, rutas, metodos)
        tabla = m.tabla_resumen()
        assert "MÉTRICAS" in tabla
        assert "Robots totales" in tabla
