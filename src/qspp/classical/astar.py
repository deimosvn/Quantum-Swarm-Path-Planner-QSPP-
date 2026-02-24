"""
qspp.classical.astar
=====================

Implementación de A* adaptada para planificación de rutas robóticas
con evasión de obstáculos.  Sirve como fallback cuando QAOA no
converge o cuando se requiere una solución determinista.

Autor: Diego Eduardo Martinez Cruz
"""

from __future__ import annotations

import heapq
import logging
import time
from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Optional, Set, Tuple

import numpy as np

from qspp.core.robot import Obstaculo, Posicion, Robot

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Nodo del grafo de búsqueda
# ---------------------------------------------------------------------------
@dataclass(order=True)
class NodoAStar:
    """Nodo para el algoritmo A*.

    Se ordena por f = g + h para la cola de prioridad.
    """

    f: float
    posicion: Posicion = field(compare=False)
    g: float = field(compare=False, default=0.0)
    h: float = field(compare=False, default=0.0)
    padre: Optional["NodoAStar"] = field(compare=False, default=None)


# ---------------------------------------------------------------------------
# Resultado A*
# ---------------------------------------------------------------------------
@dataclass
class ResultadoAStar:
    """Resultado de la planificación A* para un robot.

    Attributes
    ----------
    ruta : List[Posicion]
        Lista de waypoints desde origen hasta destino.
    distancia_total : float
        Distancia euclidiana total de la ruta.
    nodos_explorados : int
        Número de nodos expandidos durante la búsqueda.
    tiempo : float
        Tiempo de ejecución en segundos.
    exitoso : bool
        True si se encontró una ruta válida.
    """

    ruta: List[Posicion]
    distancia_total: float
    nodos_explorados: int
    tiempo: float
    exitoso: bool


# ---------------------------------------------------------------------------
# Planificador A*
# ---------------------------------------------------------------------------
class PlanificadorAStar:
    """Planificador de rutas individuales usando A* sobre un grid discreto.

    Soporta obstáculos rectangulares y margen de seguridad configurable.

    Parameters
    ----------
    area : Tuple[float, float]
        Dimensiones del plano de trabajo (ancho, alto).
    resolucion : float
        Tamaño de celda del grid de búsqueda.
    margen_seguridad : float
        Distancia mínima a obstáculos.
    """

    MOVIMIENTOS_8: List[Tuple[int, int]] = [
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1),           (0, 1),
        (1, -1),  (1, 0),  (1, 1),
    ]
    """Movimientos posibles: 8 direcciones (incluye diagonales)."""

    def __init__(
        self,
        area: Tuple[float, float] = (100.0, 100.0),
        resolucion: float = 2.0,
        margen_seguridad: float = 1.5,
    ) -> None:
        self.area = area
        self.resolucion = resolucion
        self.margen_seguridad = margen_seguridad

        self.cols = int(area[0] / resolucion)
        self.rows = int(area[1] / resolucion)

        self._grid_obstaculos: Optional[np.ndarray] = None

    # -- Métodos principales -------------------------------------------------

    def precomputar_grid(self, obstaculos: List[Obstaculo]) -> np.ndarray:
        """Construye un grid de ocupación binario a partir de los obstáculos.

        Parameters
        ----------
        obstaculos : List[Obstaculo]
            Lista de obstáculos del entorno.

        Returns
        -------
        np.ndarray
            Grid booleano (True = bloqueado).
        """
        grid = np.zeros((self.rows, self.cols), dtype=bool)
        margen = self.margen_seguridad

        for ob in obstaculos:
            x_min = max(0, int((ob.x_min - margen) / self.resolucion))
            x_max = min(self.cols - 1, int((ob.x_max + margen) / self.resolucion))
            y_min = max(0, int((ob.y_min - margen) / self.resolucion))
            y_max = min(self.rows - 1, int((ob.y_max + margen) / self.resolucion))
            grid[y_min:y_max + 1, x_min:x_max + 1] = True

        self._grid_obstaculos = grid
        logger.info(
            "Grid precomputado: %dx%d, %.1f%% bloqueado",
            self.rows, self.cols,
            100 * grid.sum() / grid.size,
        )
        return grid

    def buscar_ruta(
        self,
        robot: Robot,
        obstaculos: List[Obstaculo],
        otros_robots: Optional[List[Robot]] = None,
    ) -> ResultadoAStar:
        """Busca la ruta óptima para un robot usando A*.

        Parameters
        ----------
        robot : Robot
            Robot a planificar.
        obstaculos : List[Obstaculo]
            Obstáculos del entorno.
        otros_robots : List[Robot], optional
            Otros robots para evitar colisiones.

        Returns
        -------
        ResultadoAStar
            Resultado de la búsqueda.
        """
        t_inicio = time.perf_counter()

        # Precomputar grid si no existe
        if self._grid_obstaculos is None:
            self.precomputar_grid(obstaculos)

        grid = self._grid_obstaculos
        assert grid is not None

        # Convertir posiciones a coordenadas de grid
        inicio_grid = self._a_grid(robot.posicion)
        destino_grid = self._a_grid(robot.destino)

        # Verificar viabilidad
        if (
            not self._en_limites(inicio_grid)
            or not self._en_limites(destino_grid)
        ):
            logger.warning("Robot %s: origen o destino fuera de límites", robot.robot_id)
            return ResultadoAStar(
                ruta=[], distancia_total=0.0, nodos_explorados=0,
                tiempo=time.perf_counter() - t_inicio, exitoso=False,
            )

        if grid[inicio_grid[1], inicio_grid[0]]:
            # Buscar celda libre más cercana al inicio
            inicio_grid = self._celda_libre_cercana(inicio_grid, grid)
        if grid[destino_grid[1], destino_grid[0]]:
            destino_grid = self._celda_libre_cercana(destino_grid, grid)

        # A*
        nodo_inicio = NodoAStar(
            f=0.0,
            posicion=inicio_grid,
            g=0.0,
            h=self._heuristica(inicio_grid, destino_grid),
        )
        nodo_inicio.f = nodo_inicio.h

        abierta: List[NodoAStar] = [nodo_inicio]
        cerrada: Set[Tuple[int, int]] = set()
        n_explorados = 0

        while abierta:
            actual = heapq.heappop(abierta)

            if actual.posicion == destino_grid:
                # Reconstruir ruta
                ruta_grid = self._reconstruir_ruta(actual)
                ruta_mundo = [self._a_mundo(p) for p in ruta_grid]
                # Suavizar ruta
                ruta_suave = self._suavizar_ruta(ruta_mundo, obstaculos)
                distancia = self._calcular_distancia(ruta_suave)

                return ResultadoAStar(
                    ruta=ruta_suave,
                    distancia_total=distancia,
                    nodos_explorados=n_explorados,
                    tiempo=time.perf_counter() - t_inicio,
                    exitoso=True,
                )

            if actual.posicion in cerrada:
                continue

            cerrada.add(actual.posicion)
            n_explorados += 1

            # Expandir vecinos
            for dx, dy in self.MOVIMIENTOS_8:
                nx, ny = actual.posicion[0] + dx, actual.posicion[1] + dy
                vecino_pos: Tuple[int, int] = (nx, ny)

                if (
                    not self._en_limites(vecino_pos)
                    or vecino_pos in cerrada
                    or grid[ny, nx]
                ):
                    continue

                # Costo de movimiento (diagonal = √2)
                costo_mov = 1.414 if dx != 0 and dy != 0 else 1.0
                g_nuevo = actual.g + costo_mov
                h = self._heuristica(vecino_pos, destino_grid)

                nodo_vecino = NodoAStar(
                    f=g_nuevo + h,
                    posicion=vecino_pos,
                    g=g_nuevo,
                    h=h,
                    padre=actual,
                )
                heapq.heappush(abierta, nodo_vecino)

            # Límite de seguridad
            if n_explorados > 100_000:
                logger.warning(
                    "Robot %s: A* excedió 100k nodos, abortando", robot.robot_id
                )
                break

        t_total = time.perf_counter() - t_inicio
        logger.warning(
            "Robot %s: A* no encontró ruta (%d nodos en %.2fs)",
            robot.robot_id, n_explorados, t_total,
        )
        return ResultadoAStar(
            ruta=[robot.posicion, robot.destino],
            distancia_total=robot.distancia_a_destino,
            nodos_explorados=n_explorados,
            tiempo=t_total,
            exitoso=False,
        )

    def buscar_rutas_enjambre(
        self,
        robots: List[Robot],
        obstaculos: List[Obstaculo],
    ) -> Dict[str, ResultadoAStar]:
        """Busca rutas para todos los robots del enjambre.

        Parameters
        ----------
        robots : List[Robot]
            Lista de robots.
        obstaculos : List[Obstaculo]
            Obstáculos del entorno.

        Returns
        -------
        Dict[str, ResultadoAStar]
            Resultados indexados por robot_id.
        """
        self.precomputar_grid(obstaculos)
        resultados: Dict[str, ResultadoAStar] = {}

        for i, robot in enumerate(robots):
            otros = [r for r in robots if r.robot_id != robot.robot_id]
            resultado = self.buscar_ruta(robot, obstaculos, otros)
            resultados[robot.robot_id] = resultado

            if (i + 1) % 25 == 0:
                logger.info("A* completado: %d/%d robots", i + 1, len(robots))

        exitos = sum(1 for r in resultados.values() if r.exitoso)
        logger.info(
            "Planificación A* completada: %d/%d rutas exitosas", exitos, len(robots)
        )
        return resultados

    # -- Utilidades privadas -------------------------------------------------

    def _a_grid(self, pos: Posicion) -> Tuple[int, int]:
        """Convierte coordenadas del mundo a coordenadas de grid."""
        return (
            int(np.clip(pos[0] / self.resolucion, 0, self.cols - 1)),
            int(np.clip(pos[1] / self.resolucion, 0, self.rows - 1)),
        )

    def _a_mundo(self, pos: Tuple[int, int]) -> Posicion:
        """Convierte coordenadas de grid a coordenadas del mundo."""
        return (
            (pos[0] + 0.5) * self.resolucion,
            (pos[1] + 0.5) * self.resolucion,
        )

    def _en_limites(self, pos: Tuple[int, int]) -> bool:
        """Verifica si una posición está dentro del grid."""
        return 0 <= pos[0] < self.cols and 0 <= pos[1] < self.rows

    @staticmethod
    def _heuristica(a: Tuple[int, int], b: Tuple[int, int]) -> float:
        """Distancia octile (consistente para movimiento 8-direccional)."""
        dx = abs(a[0] - b[0])
        dy = abs(a[1] - b[1])
        return max(dx, dy) + (1.414 - 1.0) * min(dx, dy)

    @staticmethod
    def _reconstruir_ruta(nodo: NodoAStar) -> List[Tuple[int, int]]:
        """Reconstruye la ruta desde el nodo destino hasta el origen."""
        ruta: List[Tuple[int, int]] = []
        actual: Optional[NodoAStar] = nodo
        while actual is not None:
            ruta.append(actual.posicion)
            actual = actual.padre
        ruta.reverse()
        return ruta

    def _celda_libre_cercana(
        self,
        pos: Tuple[int, int],
        grid: np.ndarray,
    ) -> Tuple[int, int]:
        """Busca la celda libre más cercana a una posición bloqueada."""
        for radio in range(1, 20):
            for dx in range(-radio, radio + 1):
                for dy in range(-radio, radio + 1):
                    nx, ny = pos[0] + dx, pos[1] + dy
                    if self._en_limites((nx, ny)) and not grid[ny, nx]:
                        return (nx, ny)
        return pos  # fallback

    @staticmethod
    def _suavizar_ruta(
        ruta: List[Posicion],
        obstaculos: List[Obstaculo],
        iteraciones: int = 3,
    ) -> List[Posicion]:
        """Suaviza la ruta eliminando waypoints innecesarios.

        Algoritmo greedy: si se puede ir directamente de A a C sin
        colisión, se elimina B.
        """
        if len(ruta) <= 2:
            return ruta

        for _ in range(iteraciones):
            suave: List[Posicion] = [ruta[0]]
            i = 0
            while i < len(ruta) - 1:
                j = len(ruta) - 1
                while j > i + 1:
                    # ¿Se puede ir directo de ruta[i] a ruta[j]?
                    colision = any(
                        ob.intersecta_segmento(ruta[i], ruta[j])
                        for ob in obstaculos
                    )
                    if not colision:
                        break
                    j -= 1
                suave.append(ruta[j])
                i = j
            ruta = suave

        return ruta

    @staticmethod
    def _calcular_distancia(ruta: List[Posicion]) -> float:
        """Calcula la distancia total de una ruta."""
        if len(ruta) < 2:
            return 0.0
        total = 0.0
        for i in range(len(ruta) - 1):
            total += float(np.hypot(
                ruta[i + 1][0] - ruta[i][0],
                ruta[i + 1][1] - ruta[i][1],
            ))
        return total
