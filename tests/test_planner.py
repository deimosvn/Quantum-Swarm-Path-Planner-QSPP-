"""
tests.test_planner
==================

Tests de integración para QuantumSwarmPathPlanner.

Autor: Diego Eduardo Martinez Cruz
"""

from __future__ import annotations

import pytest

from qspp.core.robot import Robot, Obstaculo, crear_enjambre, crear_obstaculos_aleatorios
from qspp.core.planner import QuantumSwarmPathPlanner, ResultadoPlanificacion


# ---------------------------------------------------------------------------
# Planificador: solo A*
# ---------------------------------------------------------------------------
class TestPlanificadorClasico:
    """Tests del planificador usando solo A* (sin Qiskit)."""

    def test_planificacion_basica(
        self,
        enjambre_pequeno: list[Robot],
        obstaculos_pocos: list[Obstaculo],
    ) -> None:
        planner = QuantumSwarmPathPlanner(num_robots=10)
        resultado = planner.planificar_rutas(
            enjambre_pequeno, obstaculos_pocos,
            usar_quantum=False, verbose=False,
        )
        assert isinstance(resultado, ResultadoPlanificacion)
        assert len(resultado.rutas) == 10
        assert resultado.tasa_exito > 0

    def test_planificacion_50_robots(self, obstaculos_muchos: list[Obstaculo]) -> None:
        robots = crear_enjambre(50, seed=42)
        planner = QuantumSwarmPathPlanner(num_robots=50)
        resultado = planner.planificar_rutas(
            robots, obstaculos_muchos,
            usar_quantum=False, verbose=False,
        )
        assert len(resultado.rutas) == 50
        assert resultado.tasa_exito >= 70.0

    def test_resultado_tiene_distancias(
        self,
        enjambre_pequeno: list[Robot],
        obstaculos_pocos: list[Obstaculo],
    ) -> None:
        planner = QuantumSwarmPathPlanner(num_robots=10)
        resultado = planner.planificar_rutas(
            enjambre_pequeno, obstaculos_pocos,
            usar_quantum=False, verbose=False,
        )
        assert len(resultado.distancias) == 10
        assert all(d > 0 for d in resultado.distancias.values())

    def test_resultado_tiene_metodos(
        self,
        enjambre_pequeno: list[Robot],
        obstaculos_pocos: list[Obstaculo],
    ) -> None:
        planner = QuantumSwarmPathPlanner(num_robots=10)
        resultado = planner.planificar_rutas(
            enjambre_pequeno, obstaculos_pocos,
            usar_quantum=False, verbose=False,
        )
        assert all(m in ("astar", "directo") for m in resultado.metodo_usado.values())

    def test_rutas_asignadas_a_robots(
        self,
        enjambre_pequeno: list[Robot],
        obstaculos_pocos: list[Obstaculo],
    ) -> None:
        planner = QuantumSwarmPathPlanner(num_robots=10)
        planner.planificar_rutas(
            enjambre_pequeno, obstaculos_pocos,
            usar_quantum=False, verbose=False,
        )
        for robot in enjambre_pequeno:
            assert len(robot.ruta) >= 2

    def test_resumen_legible(
        self,
        enjambre_pequeno: list[Robot],
        obstaculos_pocos: list[Obstaculo],
    ) -> None:
        planner = QuantumSwarmPathPlanner(num_robots=10)
        resultado = planner.planificar_rutas(
            enjambre_pequeno, obstaculos_pocos,
            usar_quantum=False, verbose=False,
        )
        resumen = resultado.resumen()
        assert "RESUMEN" in resumen
        assert "Robots planificados" in resumen

    def test_sin_obstaculos(self, enjambre_pequeno: list[Robot]) -> None:
        planner = QuantumSwarmPathPlanner(num_robots=10)
        resultado = planner.planificar_rutas(
            enjambre_pequeno, [],
            usar_quantum=False, verbose=False,
        )
        assert resultado.tasa_exito == 100.0


# ---------------------------------------------------------------------------
# Planificador: quantum + fallback
# ---------------------------------------------------------------------------
@pytest.mark.quantum
class TestPlanificadorQuantum:
    """Tests del planificador con QAOA habilitado."""

    @pytest.mark.slow
    def test_planificacion_quantum_10_robots(
        self,
        obstaculos_pocos: list[Obstaculo],
    ) -> None:
        robots = crear_enjambre(10, seed=42)
        planner = QuantumSwarmPathPlanner(
            num_robots=10,
            n_capas_qaoa=5,
            max_iter_cobyla=20,
            n_shots=256,
            max_robots_quantum=5,
        )
        resultado = planner.planificar_rutas(
            robots, obstaculos_pocos,
            usar_quantum=True, verbose=False,
        )
        assert len(resultado.rutas) == 10
        assert resultado.tasa_exito > 0
        assert resultado.tiempo_total > 0
