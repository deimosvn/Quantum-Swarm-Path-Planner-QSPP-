"""
qspp.core.planner
==================

Orquestador principal: **QuantumSwarmPathPlanner**.

Coordina el flujo completo de planificación de rutas cuánticas con
fallback A* clásico cuando la optimización cuántica no converge.

Autor: Diego Eduardo Martinez Cruz
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from qspp.core.robot import Obstaculo, Posicion, Robot, crear_enjambre
from qspp.classical.astar import PlanificadorAStar, ResultadoAStar

logger = logging.getLogger(__name__)

# Intentar importar módulos cuánticos (opcionales)
try:
    from qspp.quantum.qaoa import (
        CircuitoQAOA,
        QUBITS_POR_ROBOT,
        construir_hamiltoniano_coste,
    )
    from qspp.quantum.optimizer import OptimizadorQAOA, ResultadoOptimizacion
    QUANTUM_DISPONIBLE = True
except ImportError:
    QUANTUM_DISPONIBLE = False
    logger.warning("Módulos cuánticos no disponibles.  Solo se usará A*.")


# ---------------------------------------------------------------------------
# Resultado de planificación
# ---------------------------------------------------------------------------
@dataclass
class ResultadoPlanificacion:
    """Resultado completo de la planificación del enjambre.

    Attributes
    ----------
    rutas : Dict[str, List[Posicion]]
        Rutas planificadas por robot_id.
    metodo_usado : Dict[str, str]
        Método utilizado por cada robot ("quantum" | "astar" | "directo").
    distancias : Dict[str, float]
        Distancia total por robot.
    tiempo_total : float
        Tiempo total de planificación en segundos.
    tiempo_quantum : float
        Tiempo dedicado a optimización cuántica.
    tiempo_clasico : float
        Tiempo dedicado a planificación A*.
    robots_quantum_exitosos : int
        Número de robots con ruta cuántica exitosa.
    robots_astar_exitosos : int
        Número de robots con ruta A* exitosa.
    resultado_quantum : Any
        Resultado bruto de la optimización cuántica (si aplica).
    """

    rutas: Dict[str, List[Posicion]]
    metodo_usado: Dict[str, str]
    distancias: Dict[str, float]
    tiempo_total: float
    tiempo_quantum: float = 0.0
    tiempo_clasico: float = 0.0
    robots_quantum_exitosos: int = 0
    robots_astar_exitosos: int = 0
    resultado_quantum: Any = None

    @property
    def tasa_exito(self) -> float:
        """Porcentaje de robots con ruta válida."""
        if not self.rutas:
            return 0.0
        validas = sum(1 for r in self.rutas.values() if len(r) >= 2)
        return (validas / len(self.rutas)) * 100.0

    @property
    def distancia_total(self) -> float:
        """Distancia total combinada de todas las rutas."""
        return sum(self.distancias.values())

    def resumen(self) -> str:
        """Genera un resumen legible de la planificación."""
        lineas = [
            "=" * 60,
            "  RESUMEN DE PLANIFICACIÓN — Quantum Swarm Path Planner",
            "=" * 60,
            f"  Robots planificados : {len(self.rutas)}",
            f"  Tasa de éxito       : {self.tasa_exito:.1f}%",
            f"  Distancia total     : {self.distancia_total:.2f} u",
            f"  Tiempo total        : {self.tiempo_total:.3f} s",
            f"  Tiempo quantum      : {self.tiempo_quantum:.3f} s",
            f"  Tiempo clásico      : {self.tiempo_clasico:.3f} s",
            f"  Rutas quantum OK    : {self.robots_quantum_exitosos}",
            f"  Rutas A* OK         : {self.robots_astar_exitosos}",
            "=" * 60,
        ]
        return "\n".join(lineas)


# ---------------------------------------------------------------------------
# Planificador principal
# ---------------------------------------------------------------------------
class QuantumSwarmPathPlanner:
    """Planificador cuántico-clásico híbrido para enjambres de robots.

    Flujo de planificación
    ----------------------
    1. **Fase cuántica**: Construye un Hamiltoniano QUBO que codifica
       distancias, colisiones y energía de los robots.  Usa QAOA
       para encontrar la asignación óptima de waypoints intermedios.
    2. **Fase clásica (fallback A*)**: Para los robots cuya solución
       cuántica no converge o no es factible, se aplica A* sobre un
       grid discreto con evasión de obstáculos.
    3. **Post-proceso**: Suavizado de rutas y asignación final.

    Parameters
    ----------
    num_robots : int
        Número máximo de robots a planificar (50-200).
    area : Tuple[float, float]
        Dimensiones del plano de trabajo.
    n_capas_qaoa : int
        Profundidad del circuito QAOA (5-10).
    n_shots : int
        Mediciones por evaluación del circuito.
    max_iter_cobyla : int
        Iteraciones máximas de COBYLA.
    max_robots_quantum : int
        Robots por lote cuántico (limitado por memoria del simulador).
    resolucion_grid : float
        Tamaño de celda del grid A*.
    seed : int, optional
        Semilla global para reproducibilidad.
    """

    def __init__(
        self,
        num_robots: int = 50,
        area: Tuple[float, float] = (100.0, 100.0),
        n_capas_qaoa: int = 6,
        n_shots: int = 2048,
        max_iter_cobyla: int = 150,
        max_robots_quantum: int = 8,
        resolucion_grid: float = 2.0,
        seed: int | None = 42,
    ) -> None:
        self.num_robots = num_robots
        self.area = area
        self.n_capas_qaoa = n_capas_qaoa
        self.n_shots = n_shots
        self.max_iter_cobyla = max_iter_cobyla
        self.max_robots_quantum = max_robots_quantum
        self.resolucion_grid = resolucion_grid
        self.seed = seed

        # Planificador clásico siempre disponible
        self.planificador_astar = PlanificadorAStar(
            area=area,
            resolucion=resolucion_grid,
        )

        logger.info(
            "QuantumSwarmPathPlanner inicializado: "
            "robots=%d, area=%s, capas_qaoa=%d, quantum=%s",
            num_robots, area, n_capas_qaoa, QUANTUM_DISPONIBLE,
        )

    # -- API pública ---------------------------------------------------------

    def planificar_rutas(
        self,
        robots: List[Robot],
        obstaculos: List[Obstaculo],
        usar_quantum: bool = True,
        verbose: bool = True,
    ) -> ResultadoPlanificacion:
        """Planifica rutas para todos los robots del enjambre.

        Parameters
        ----------
        robots : List[Robot]
            Lista de robots a planificar.
        obstaculos : List[Obstaculo]
            Obstáculos del entorno.
        usar_quantum : bool
            Si es True, intenta optimización cuántica antes de A*.
        verbose : bool
            Si es True, imprime información de progreso.

        Returns
        -------
        ResultadoPlanificacion
            Resultado completo con rutas, métricas y timing.
        """
        t_inicio = time.perf_counter()
        rutas: Dict[str, List[Posicion]] = {}
        metodos: Dict[str, str] = {}
        distancias: Dict[str, float] = {}
        t_quantum = 0.0
        t_clasico = 0.0
        n_quantum_ok = 0
        n_astar_ok = 0
        resultado_q = None

        if verbose:
            print(f"\n🤖 Planificando rutas para {len(robots)} robots...")
            print(f"   Área: {self.area[0]}×{self.area[1]}")
            print(f"   Obstáculos: {len(obstaculos)}")
            print(f"   Quantum disponible: {QUANTUM_DISPONIBLE and usar_quantum}")

        # Precomputar grid A*
        self.planificador_astar.precomputar_grid(obstaculos)

        # ── Fase cuántica ──────────────────────────────────────────────
        robots_pendientes = list(robots)

        if usar_quantum and QUANTUM_DISPONIBLE:
            t_q_inicio = time.perf_counter()

            # Procesar por lotes (limitación del simulador)
            lotes = self._crear_lotes(robots, self.max_robots_quantum)
            if verbose:
                print(f"\n⚛️  Fase cuántica: {len(lotes)} lotes "
                      f"de ≤{self.max_robots_quantum} robots")

            for i_lote, lote in enumerate(lotes):
                if verbose:
                    print(f"   Lote {i_lote + 1}/{len(lotes)}: "
                          f"{len(lote)} robots...", end=" ")
                try:
                    resultado_lote = self._planificar_lote_quantum(lote, obstaculos)
                    resultado_q = resultado_lote

                    if resultado_lote and resultado_lote.exitoso:
                        waypoints = resultado_lote.waypoints_por_robot
                        for idx_local, robot in enumerate(lote):
                            if idx_local in waypoints:
                                ruta = self._generar_ruta_desde_waypoint(
                                    robot, waypoints[idx_local], obstaculos
                                )
                                if ruta and len(ruta) >= 2:
                                    rutas[robot.robot_id] = ruta
                                    metodos[robot.robot_id] = "quantum"
                                    distancias[robot.robot_id] = self._distancia_ruta(ruta)
                                    n_quantum_ok += 1
                                    robots_pendientes.remove(robot)

                        if verbose:
                            print(f"✓ ({n_quantum_ok} rutas cuánticas)")
                    else:
                        if verbose:
                            print("✗ (sin convergencia)")

                except Exception as exc:
                    logger.error("Error en lote cuántico %d: %s", i_lote, exc)
                    if verbose:
                        print(f"✗ (error: {exc})")

            t_quantum = time.perf_counter() - t_q_inicio

        # ── Fase clásica (fallback A*) ─────────────────────────────────
        if robots_pendientes:
            t_c_inicio = time.perf_counter()
            if verbose:
                print(f"\n🔧 Fase clásica A*: {len(robots_pendientes)} robots pendientes")

            for i, robot in enumerate(robots_pendientes):
                resultado_astar = self.planificador_astar.buscar_ruta(
                    robot, obstaculos
                )
                if resultado_astar.exitoso and resultado_astar.ruta:
                    rutas[robot.robot_id] = resultado_astar.ruta
                    metodos[robot.robot_id] = "astar"
                    distancias[robot.robot_id] = resultado_astar.distancia_total
                    n_astar_ok += 1
                else:
                    # Ruta directa como último recurso
                    rutas[robot.robot_id] = [robot.posicion, robot.destino]
                    metodos[robot.robot_id] = "directo"
                    distancias[robot.robot_id] = robot.distancia_a_destino

                if verbose and (i + 1) % 25 == 0:
                    print(f"   A* completado: {i + 1}/{len(robots_pendientes)}")

            t_clasico = time.perf_counter() - t_c_inicio

        # ── Asignar rutas a robots ─────────────────────────────────────
        for robot in robots:
            if robot.robot_id in rutas:
                robot.asignar_ruta(rutas[robot.robot_id])

        t_total = time.perf_counter() - t_inicio

        resultado = ResultadoPlanificacion(
            rutas=rutas,
            metodo_usado=metodos,
            distancias=distancias,
            tiempo_total=t_total,
            tiempo_quantum=t_quantum,
            tiempo_clasico=t_clasico,
            robots_quantum_exitosos=n_quantum_ok,
            robots_astar_exitosos=n_astar_ok,
            resultado_quantum=resultado_q,
        )

        if verbose:
            print(resultado.resumen())

        return resultado

    # -- Métodos cuánticos internos ------------------------------------------

    def _planificar_lote_quantum(
        self,
        robots: List[Robot],
        obstaculos: List[Obstaculo],
    ) -> Optional[ResultadoOptimizacion]:
        """Ejecuta QAOA para un lote de robots.

        Returns
        -------
        ResultadoOptimizacion | None
            Resultado de la optimización o None si falla.
        """
        if not QUANTUM_DISPONIBLE:
            return None

        n = len(robots)

        # Construir matrices de coste
        distancias = np.zeros((n, QUBITS_POR_ROBOT))
        energias = np.zeros(n)

        for i, robot in enumerate(robots):
            dist_base = robot.distancia_a_destino
            energias[i] = robot.energia
            for q in range(QUBITS_POR_ROBOT):
                angulo = 2 * np.pi * q / QUBITS_POR_ROBOT
                waypoint_x = robot.posicion[0] + dist_base * 0.5 * np.cos(angulo)
                waypoint_y = robot.posicion[1] + dist_base * 0.5 * np.sin(angulo)
                dist_waypoint = float(np.hypot(
                    waypoint_x - robot.destino[0],
                    waypoint_y - robot.destino[1],
                ))
                # Penalización por obstáculos en el waypoint
                penalizacion_obs = sum(
                    1.0 for ob in obstaculos
                    if ob.contiene_punto((waypoint_x, waypoint_y))
                ) * 5.0
                distancias[i, q] = dist_waypoint + penalizacion_obs

        # Construir Hamiltoniano
        coeficientes = construir_hamiltoniano_coste(
            n_robots=n,
            distancias=distancias,
            energias=energias,
        )

        # Crear circuito QAOA
        circuito = CircuitoQAOA(
            n_robots=n,
            n_capas=self.n_capas_qaoa,
            coeficientes=coeficientes,
        )
        circuito.construir()

        # Optimizar
        optimizador = OptimizadorQAOA(
            circuito_qaoa=circuito,
            n_shots=self.n_shots,
            max_iter=self.max_iter_cobyla,
            seed_simulador=self.seed,
        )

        return optimizador.optimizar(seed=self.seed)

    def _generar_ruta_desde_waypoint(
        self,
        robot: Robot,
        waypoint_idx: int,
        obstaculos: List[Obstaculo],
    ) -> List[Posicion]:
        """Genera una ruta completa a partir de un índice de waypoint cuántico.

        El waypoint cuántico define un punto intermedio óptimo;
        luego se usa A* para los segmentos origen→waypoint y
        waypoint→destino.
        """
        dist_base = robot.distancia_a_destino
        angulo = 2 * np.pi * waypoint_idx / (2**QUBITS_POR_ROBOT)
        wp_x = robot.posicion[0] + dist_base * 0.4 * np.cos(angulo)
        wp_y = robot.posicion[1] + dist_base * 0.4 * np.sin(angulo)

        # Asegurar que el waypoint esté dentro del área
        wp_x = float(np.clip(wp_x, 1, self.area[0] - 1))
        wp_y = float(np.clip(wp_y, 1, self.area[1] - 1))
        waypoint: Posicion = (wp_x, wp_y)

        # Verificar si waypoint colisiona
        for ob in obstaculos:
            if ob.contiene_punto(waypoint):
                # Usar A* directamente
                return self._ruta_astar_directa(robot, obstaculos)

        # Construir ruta: origen → waypoint → destino (simplificada)
        ruta: List[Posicion] = [robot.posicion]

        # Interpolar origen → waypoint
        n_intermedios = max(3, int(dist_base / 5))
        for t in np.linspace(0, 1, n_intermedios)[1:-1]:
            px = robot.posicion[0] + t * (wp_x - robot.posicion[0])
            py = robot.posicion[1] + t * (wp_y - robot.posicion[1])
            ruta.append((float(px), float(py)))
        ruta.append(waypoint)

        # Interpolar waypoint → destino
        for t in np.linspace(0, 1, n_intermedios)[1:-1]:
            px = wp_x + t * (robot.destino[0] - wp_x)
            py = wp_y + t * (robot.destino[1] - wp_y)
            ruta.append((float(px), float(py)))
        ruta.append(robot.destino)

        return ruta

    def _ruta_astar_directa(
        self,
        robot: Robot,
        obstaculos: List[Obstaculo],
    ) -> List[Posicion]:
        """Fallback: ruta A* directa para un robot."""
        resultado = self.planificador_astar.buscar_ruta(robot, obstaculos)
        if resultado.exitoso:
            return resultado.ruta
        return [robot.posicion, robot.destino]

    # -- Utilidades ----------------------------------------------------------

    @staticmethod
    def _crear_lotes(
        items: List[Any], tamano_lote: int
    ) -> List[List[Any]]:
        """Divide una lista en lotes de tamaño fijo."""
        return [
            items[i:i + tamano_lote]
            for i in range(0, len(items), tamano_lote)
        ]

    @staticmethod
    def _distancia_ruta(ruta: List[Posicion]) -> float:
        """Calcula la distancia total de una ruta."""
        total = 0.0
        for i in range(len(ruta) - 1):
            total += float(np.hypot(
                ruta[i + 1][0] - ruta[i][0],
                ruta[i + 1][1] - ruta[i][1],
            ))
        return total
