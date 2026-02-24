"""
qspp.analysis.metrics
=====================

Cálculo de métricas cuantitativas para evaluación de la planificación:
distancia, energía, colisiones, tiempo de ejecución.

Autor: Diego Eduardo Martinez Cruz
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from qspp.core.robot import Obstaculo, Posicion, Robot

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Métricas de una ruta individual
# ---------------------------------------------------------------------------
@dataclass
class MetricasRuta:
    """Métricas cuantitativas de una ruta planificada.

    Attributes
    ----------
    robot_id : str
        Identificador del robot.
    distancia_total : float
        Distancia euclidiana total recorrida.
    distancia_directa : float
        Distancia en línea recta origen → destino.
    ratio_eficiencia : float
        directa / total (1.0 = óptimo, <1.0 = desvío).
    energia_consumida : float
        Energía total estimada consumida.
    energia_restante : float
        Energía restante tras completar la ruta.
    n_waypoints : int
        Número de puntos intermedios.
    colisiones_obstaculos : int
        Segmentos que cruzan obstáculos.
    proximidad_min_obstaculo : float
        Distancia mínima a cualquier obstáculo.
    velocidad_media : float
        Velocidad media estimada.
    suavidad : float
        Métrica de suavidad (menor = más suave).
    metodo : str
        Método de planificación usado.
    """

    robot_id: str
    distancia_total: float = 0.0
    distancia_directa: float = 0.0
    ratio_eficiencia: float = 0.0
    energia_consumida: float = 0.0
    energia_restante: float = 0.0
    n_waypoints: int = 0
    colisiones_obstaculos: int = 0
    proximidad_min_obstaculo: float = float("inf")
    velocidad_media: float = 0.0
    suavidad: float = 0.0
    metodo: str = "desconocido"


# ---------------------------------------------------------------------------
# Métricas globales del enjambre
# ---------------------------------------------------------------------------
@dataclass
class MetricasEnjambre:
    """Métricas agregadas de todo el enjambre.

    Attributes
    ----------
    n_robots : int
        Total de robots.
    distancia_total : float
        Suma de todas las distancias.
    distancia_media : float
        Distancia media por robot.
    distancia_std : float
        Desviación estándar de distancias.
    energia_total_consumida : float
        Energía total consumida por el enjambre.
    eficiencia_media : float
        Ratio de eficiencia medio.
    colisiones_totales : int
        Total de colisiones con obstáculos.
    colisiones_entre_robots : int
        Pares de robots cuyas rutas se cruzan.
    tasa_exito : float
        Porcentaje de robots con ruta válida.
    tiempo_planificacion : float
        Tiempo total de planificación.
    robots_quantum : int
        Robots planificados con QAOA.
    robots_astar : int
        Robots planificados con A*.
    metricas_individuales : List[MetricasRuta]
        Métricas detalladas por robot.
    """

    n_robots: int = 0
    distancia_total: float = 0.0
    distancia_media: float = 0.0
    distancia_std: float = 0.0
    energia_total_consumida: float = 0.0
    eficiencia_media: float = 0.0
    colisiones_totales: int = 0
    colisiones_entre_robots: int = 0
    tasa_exito: float = 0.0
    tiempo_planificacion: float = 0.0
    robots_quantum: int = 0
    robots_astar: int = 0
    metricas_individuales: List[MetricasRuta] = field(default_factory=list)

    def tabla_resumen(self) -> str:
        """Genera una tabla de resumen formateada."""
        lineas = [
            "┌────────────────────────────────────────────────────────┐",
            "│      MÉTRICAS DEL ENJAMBRE — QSPP                     │",
            "├────────────────────────────────────────────────────────┤",
            f"│  Robots totales          : {self.n_robots:<26}│",
            f"│  Distancia total         : {self.distancia_total:<26.2f}│",
            f"│  Distancia media         : {self.distancia_media:<26.2f}│",
            f"│  Desv. estándar dist.    : {self.distancia_std:<26.2f}│",
            f"│  Energía consumida       : {self.energia_total_consumida:<26.2f}│",
            f"│  Eficiencia media        : {self.eficiencia_media:<26.2%}│",
            f"│  Colisiones obstáculos   : {self.colisiones_totales:<26}│",
            f"│  Colisiones entre robots : {self.colisiones_entre_robots:<26}│",
            f"│  Tasa de éxito           : {self.tasa_exito:<26.1%}│",
            f"│  Tiempo planificación    : {self.tiempo_planificacion:<26.3f}│",
            f"│  Rutas quantum           : {self.robots_quantum:<26}│",
            f"│  Rutas A*                : {self.robots_astar:<26}│",
            "└────────────────────────────────────────────────────────┘",
        ]
        return "\n".join(lineas)


# ---------------------------------------------------------------------------
# Calculador de métricas
# ---------------------------------------------------------------------------
class CalculadorMetricas:
    """Motor de cálculo de métricas para rutas planificadas.

    Parameters
    ----------
    obstaculos : List[Obstaculo]
        Obstáculos del entorno.
    umbral_colision_robots : float
        Distancia mínima entre robots para considerar colisión.
    """

    def __init__(
        self,
        obstaculos: List[Obstaculo],
        umbral_colision_robots: float = 3.0,
    ) -> None:
        self.obstaculos = obstaculos
        self.umbral_colision_robots = umbral_colision_robots

    # -- Métricas individuales -----------------------------------------------

    def calcular_metricas_robot(
        self,
        robot: Robot,
        ruta: List[Posicion],
        metodo: str = "desconocido",
    ) -> MetricasRuta:
        """Calcula métricas completas para un robot y su ruta.

        Parameters
        ----------
        robot : Robot
            Robot evaluado.
        ruta : List[Posicion]
            Ruta planificada.
        metodo : str
            Método usado ("quantum", "astar", "directo").

        Returns
        -------
        MetricasRuta
            Métricas detalladas.
        """
        dist_total = self._distancia_ruta(ruta)
        dist_directa = float(np.hypot(
            robot.destino[0] - robot.posicion[0],
            robot.destino[1] - robot.posicion[1],
        ))
        ratio = dist_directa / dist_total if dist_total > 0 else 1.0

        # Energía estimada
        factor_carga = 1.0 + 0.01 * robot.peso_carga
        energia_consumida = dist_total * 0.5 * factor_carga
        energia_restante = max(0.0, robot.energia - energia_consumida)

        # Colisiones con obstáculos
        n_colisiones = 0
        prox_min = float("inf")
        for i in range(len(ruta) - 1):
            for ob in self.obstaculos:
                if ob.intersecta_segmento(ruta[i], ruta[i + 1]):
                    n_colisiones += 1
                # Distancia mínima al centro del obstáculo
                punto_medio = (
                    (ruta[i][0] + ruta[i + 1][0]) / 2,
                    (ruta[i][1] + ruta[i + 1][1]) / 2,
                )
                dist_ob = float(np.hypot(
                    punto_medio[0] - ob.centro[0],
                    punto_medio[1] - ob.centro[1],
                ))
                prox_min = min(prox_min, dist_ob)

        # Suavidad (suma de cambios de ángulo)
        suavidad = self._calcular_suavidad(ruta)

        return MetricasRuta(
            robot_id=robot.robot_id,
            distancia_total=dist_total,
            distancia_directa=dist_directa,
            ratio_eficiencia=ratio,
            energia_consumida=energia_consumida,
            energia_restante=energia_restante,
            n_waypoints=len(ruta),
            colisiones_obstaculos=n_colisiones,
            proximidad_min_obstaculo=prox_min if prox_min != float("inf") else 0.0,
            velocidad_media=robot.velocidad_max * 0.8,  # Estimación conservadora
            suavidad=suavidad,
            metodo=metodo,
        )

    # -- Métricas del enjambre -----------------------------------------------

    def calcular_metricas_enjambre(
        self,
        robots: List[Robot],
        rutas: Dict[str, List[Posicion]],
        metodos: Dict[str, str],
        tiempo_planificacion: float = 0.0,
    ) -> MetricasEnjambre:
        """Calcula métricas agregadas del enjambre completo.

        Parameters
        ----------
        robots : List[Robot]
            Lista de robots.
        rutas : Dict[str, List[Posicion]]
            Rutas por robot_id.
        metodos : Dict[str, str]
            Métodos usados por robot_id.
        tiempo_planificacion : float
            Tiempo total de planificación.

        Returns
        -------
        MetricasEnjambre
            Métricas agregadas.
        """
        metricas_ind: List[MetricasRuta] = []

        for robot in robots:
            ruta = rutas.get(robot.robot_id, [robot.posicion, robot.destino])
            metodo = metodos.get(robot.robot_id, "desconocido")
            metricas = self.calcular_metricas_robot(robot, ruta, metodo)
            metricas_ind.append(metricas)

        distancias = [m.distancia_total for m in metricas_ind]

        # Colisiones entre robots
        colisiones_robots = self._detectar_colisiones_entre_robots(robots, rutas)

        n_quantum = sum(1 for m in metodos.values() if m == "quantum")
        n_astar = sum(1 for m in metodos.values() if m == "astar")
        n_validas = sum(1 for r in rutas.values() if len(r) >= 2)

        return MetricasEnjambre(
            n_robots=len(robots),
            distancia_total=sum(distancias),
            distancia_media=float(np.mean(distancias)) if distancias else 0.0,
            distancia_std=float(np.std(distancias)) if distancias else 0.0,
            energia_total_consumida=sum(m.energia_consumida for m in metricas_ind),
            eficiencia_media=(
                float(np.mean([m.ratio_eficiencia for m in metricas_ind]))
                if metricas_ind else 0.0
            ),
            colisiones_totales=sum(m.colisiones_obstaculos for m in metricas_ind),
            colisiones_entre_robots=colisiones_robots,
            tasa_exito=n_validas / len(robots) if robots else 0.0,
            tiempo_planificacion=tiempo_planificacion,
            robots_quantum=n_quantum,
            robots_astar=n_astar,
            metricas_individuales=metricas_ind,
        )

    # -- Utilidades privadas -------------------------------------------------

    @staticmethod
    def _distancia_ruta(ruta: List[Posicion]) -> float:
        """Distancia euclidiana total de una ruta."""
        if len(ruta) < 2:
            return 0.0
        total = 0.0
        for i in range(len(ruta) - 1):
            total += float(np.hypot(
                ruta[i + 1][0] - ruta[i][0],
                ruta[i + 1][1] - ruta[i][1],
            ))
        return total

    @staticmethod
    def _calcular_suavidad(ruta: List[Posicion]) -> float:
        """Calcula la suavidad como la suma de cambios de ángulo."""
        if len(ruta) < 3:
            return 0.0
        total = 0.0
        for i in range(1, len(ruta) - 1):
            v1 = (ruta[i][0] - ruta[i - 1][0], ruta[i][1] - ruta[i - 1][1])
            v2 = (ruta[i + 1][0] - ruta[i][0], ruta[i + 1][1] - ruta[i][1])
            norm1 = np.hypot(*v1)
            norm2 = np.hypot(*v2)
            if norm1 > 0 and norm2 > 0:
                cos_angle = np.clip(
                    (v1[0] * v2[0] + v1[1] * v2[1]) / (norm1 * norm2),
                    -1.0, 1.0,
                )
                total += abs(np.arccos(cos_angle))
        return float(total)

    def _detectar_colisiones_entre_robots(
        self,
        robots: List[Robot],
        rutas: Dict[str, List[Posicion]],
    ) -> int:
        """Detecta pares de robots cuyas rutas se aproximan demasiado.

        Muestrea puntos de cada ruta y verifica proximidad.
        """
        colisiones = 0
        n_muestras = 10

        for i in range(len(robots)):
            ruta_i = rutas.get(robots[i].robot_id, [])
            if len(ruta_i) < 2:
                continue
            puntos_i = self._muestrear_ruta(ruta_i, n_muestras)

            for j in range(i + 1, len(robots)):
                ruta_j = rutas.get(robots[j].robot_id, [])
                if len(ruta_j) < 2:
                    continue
                puntos_j = self._muestrear_ruta(ruta_j, n_muestras)

                for pi, pj in zip(puntos_i, puntos_j):
                    dist = float(np.hypot(pi[0] - pj[0], pi[1] - pj[1]))
                    if dist < self.umbral_colision_robots:
                        colisiones += 1
                        break

        return colisiones

    @staticmethod
    def _muestrear_ruta(ruta: List[Posicion], n: int) -> List[Posicion]:
        """Muestrea n puntos uniformemente sobre la ruta."""
        if len(ruta) <= n:
            return ruta
        indices = np.linspace(0, len(ruta) - 1, n, dtype=int)
        return [ruta[i] for i in indices]
