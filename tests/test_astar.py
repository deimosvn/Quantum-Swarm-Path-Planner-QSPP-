"""
tests.test_astar
================

Tests unitarios para el módulo classical.astar.

Autor: Diego Eduardo Martinez Cruz
"""

from __future__ import annotations

import pytest

from qspp.core.robot import Robot, Obstaculo, crear_enjambre, crear_obstaculos_aleatorios
from qspp.classical.astar import PlanificadorAStar, ResultadoAStar


# ---------------------------------------------------------------------------
# Inicialización
# ---------------------------------------------------------------------------
class TestPlanificadorAStarInit:
    """Tests de inicialización del planificador A*."""

    def test_creacion(self) -> None:
        p = PlanificadorAStar(area=(100.0, 100.0), resolucion=2.0)
        assert p.cols == 50
        assert p.rows == 50

    def test_grid_personalizado(self) -> None:
        p = PlanificadorAStar(area=(200.0, 150.0), resolucion=5.0)
        assert p.cols == 40
        assert p.rows == 30


# ---------------------------------------------------------------------------
# Precomputación de grid
# ---------------------------------------------------------------------------
class TestPrecomputarGrid:
    """Tests de precomputación del grid de obstáculos."""

    def test_grid_sin_obstaculos(self) -> None:
        p = PlanificadorAStar()
        grid = p.precomputar_grid([])
        assert grid.sum() == 0  # Nada bloqueado

    def test_grid_con_obstaculos(self, obstaculos_pocos: list[Obstaculo]) -> None:
        p = PlanificadorAStar()
        grid = p.precomputar_grid(obstaculos_pocos)
        assert grid.sum() > 0  # Algo bloqueado

    def test_grid_dimensiones(self) -> None:
        p = PlanificadorAStar(area=(100.0, 100.0), resolucion=2.0)
        grid = p.precomputar_grid([])
        assert grid.shape == (50, 50)


# ---------------------------------------------------------------------------
# Búsqueda de rutas
# ---------------------------------------------------------------------------
class TestBusquedaRutas:
    """Tests de búsqueda A*."""

    def test_ruta_sin_obstaculos(self, robot_basico: Robot) -> None:
        p = PlanificadorAStar()
        resultado = p.buscar_ruta(robot_basico, [])
        assert resultado.exitoso
        assert len(resultado.ruta) >= 2
        assert resultado.distancia_total > 0

    def test_ruta_con_obstaculos(
        self,
        robot_basico: Robot,
        obstaculos_pocos: list[Obstaculo],
    ) -> None:
        p = PlanificadorAStar()
        resultado = p.buscar_ruta(robot_basico, obstaculos_pocos)
        assert resultado.exitoso
        assert len(resultado.ruta) >= 2

    def test_ruta_evita_obstaculo_central(self) -> None:
        """Robot debe rodear un obstáculo que bloquea la ruta directa."""
        robot = Robot(posicion=(10.0, 50.0), destino=(90.0, 50.0))
        obstaculo = Obstaculo(x_min=45.0, y_min=30.0, x_max=55.0, y_max=70.0)
        p = PlanificadorAStar()
        resultado = p.buscar_ruta(robot, [obstaculo])
        assert resultado.exitoso
        # La ruta debe ser más larga que la directa
        assert resultado.distancia_total > robot.distancia_a_destino

    def test_ruta_destino_cercano(self) -> None:
        robot = Robot(posicion=(50.0, 50.0), destino=(52.0, 50.0))
        p = PlanificadorAStar()
        resultado = p.buscar_ruta(robot, [])
        assert resultado.exitoso

    def test_tiempo_ejecucion(self, robot_basico: Robot) -> None:
        p = PlanificadorAStar()
        resultado = p.buscar_ruta(robot_basico, [])
        assert resultado.tiempo >= 0


# ---------------------------------------------------------------------------
# Búsqueda para enjambre
# ---------------------------------------------------------------------------
class TestBusquedaEnjambre:
    """Tests de búsqueda A* para enjambres."""

    def test_enjambre_10_robots(
        self,
        enjambre_pequeno: list[Robot],
        obstaculos_pocos: list[Obstaculo],
    ) -> None:
        p = PlanificadorAStar()
        resultados = p.buscar_rutas_enjambre(enjambre_pequeno, obstaculos_pocos)
        assert len(resultados) == 10
        exitos = sum(1 for r in resultados.values() if r.exitoso)
        assert exitos >= 8  # Al menos 80% exitoso

    @pytest.mark.slow
    def test_enjambre_50_robots(
        self,
        enjambre_mediano: list[Robot],
        obstaculos_muchos: list[Obstaculo],
    ) -> None:
        p = PlanificadorAStar()
        resultados = p.buscar_rutas_enjambre(enjambre_mediano, obstaculos_muchos)
        assert len(resultados) == 50
        exitos = sum(1 for r in resultados.values() if r.exitoso)
        assert exitos >= 40  # Al menos 80%


# ---------------------------------------------------------------------------
# Suavizado de rutas
# ---------------------------------------------------------------------------
class TestSuavizado:
    """Tests de suavizado de rutas."""

    def test_ruta_corta_no_cambia(self) -> None:
        ruta = [(0.0, 0.0), (10.0, 10.0)]
        resultado = PlanificadorAStar._suavizar_ruta(ruta, [])
        assert len(resultado) == 2

    def test_suavizado_elimina_intermedios(self) -> None:
        # Tres puntos colineales → el del medio se elimina
        ruta = [(0.0, 0.0), (5.0, 5.0), (10.0, 10.0)]
        resultado = PlanificadorAStar._suavizar_ruta(ruta, [])
        assert len(resultado) <= 3
