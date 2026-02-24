"""
qspp.core.robot
================

Definiciones de entidades del dominio: Robot, Obstáculo y estados.

Autor: Diego Eduardo Martinez Cruz
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import List, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Tipos auxiliares
# ---------------------------------------------------------------------------
Posicion = Tuple[float, float]
"""Coordenada (x, y) en el plano de trabajo."""


class RobotStatus(Enum):
    """Estado operativo de un robot dentro del enjambre."""

    IDLE = auto()
    EN_RUTA = auto()
    LLEGADO = auto()
    ERROR = auto()
    SIN_ENERGIA = auto()


# ---------------------------------------------------------------------------
# Obstáculo
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Obstaculo:
    """Área rectangular bloqueante en el plano de trabajo.

    Parameters
    ----------
    x_min : float
        Coordenada X mínima del obstáculo.
    y_min : float
        Coordenada Y mínima del obstáculo.
    x_max : float
        Coordenada X máxima del obstáculo.
    y_max : float
        Coordenada Y máxima del obstáculo.
    """

    x_min: float
    y_min: float
    x_max: float
    y_max: float

    def contiene_punto(self, punto: Posicion) -> bool:
        """Verifica si un punto (x, y) está dentro del obstáculo."""
        x, y = punto
        return self.x_min <= x <= self.x_max and self.y_min <= y <= self.y_max

    def intersecta_segmento(self, p1: Posicion, p2: Posicion, pasos: int = 20) -> bool:
        """Verifica si un segmento de línea entre p1 y p2 cruza el obstáculo.

        Realiza muestreo discreto del segmento para detectar colisiones.
        """
        for t in np.linspace(0.0, 1.0, pasos):
            px = p1[0] + t * (p2[0] - p1[0])
            py = p1[1] + t * (p2[1] - p1[1])
            if self.contiene_punto((px, py)):
                return True
        return False

    @property
    def centro(self) -> Posicion:
        """Centro geométrico del obstáculo."""
        return ((self.x_min + self.x_max) / 2, (self.y_min + self.y_max) / 2)

    @property
    def area(self) -> float:
        """Área del obstáculo."""
        return (self.x_max - self.x_min) * (self.y_max - self.y_min)


# ---------------------------------------------------------------------------
# Robot
# ---------------------------------------------------------------------------
@dataclass
class Robot:
    """Representación de un robot autónomo dentro del enjambre.

    Parameters
    ----------
    robot_id : str
        Identificador único del robot.
    posicion : Posicion
        Coordenadas actuales (x, y).
    destino : Posicion
        Coordenadas objetivo (x, y).
    energia : float
        Nivel de energía en el rango [0.0, 100.0].
    velocidad_max : float
        Velocidad máxima en unidades/paso.
    peso_carga : float
        Peso de carga transportada (afecta consumo energético).
    """

    robot_id: str = field(default_factory=lambda: f"R-{uuid.uuid4().hex[:8].upper()}")
    posicion: Posicion = (0.0, 0.0)
    destino: Posicion = (10.0, 10.0)
    energia: float = 100.0
    velocidad_max: float = 2.0
    peso_carga: float = 0.0
    status: RobotStatus = RobotStatus.IDLE
    ruta: List[Posicion] = field(default_factory=list)
    _historial_energia: List[float] = field(default_factory=list, repr=False)

    def __post_init__(self) -> None:
        """Validaciones post-inicialización."""
        if not 0.0 <= self.energia <= 100.0:
            raise ValueError(f"Energía debe estar en [0, 100], recibido: {self.energia}")
        if self.velocidad_max <= 0:
            raise ValueError(f"Velocidad máxima debe ser positiva, recibido: {self.velocidad_max}")
        self._historial_energia.append(self.energia)

    # -- Propiedades ----------------------------------------------------------

    @property
    def distancia_a_destino(self) -> float:
        """Distancia euclidiana desde la posición actual al destino."""
        return float(np.hypot(
            self.destino[0] - self.posicion[0],
            self.destino[1] - self.posicion[1],
        ))

    @property
    def puede_operar(self) -> bool:
        """Indica si el robot tiene energía suficiente para moverse."""
        return self.energia > 5.0 and self.status != RobotStatus.ERROR

    @property
    def progreso(self) -> float:
        """Progreso hacia el destino como porcentaje [0, 100]."""
        if not self.ruta:
            return 0.0
        total = self._distancia_ruta(self.ruta)
        if total == 0:
            return 100.0
        recorrido = self._distancia_ruta(self.ruta[: self._indice_actual + 1]) if hasattr(self, "_indice_actual") else 0.0
        return min(100.0, (recorrido / total) * 100.0)

    # -- Métodos públicos -----------------------------------------------------

    def consumir_energia(self, distancia: float) -> float:
        """Calcula y aplica el consumo energético por moverse una distancia.

        El consumo aumenta linealmente con el peso de carga.

        Returns
        -------
        float
            Energía consumida.
        """
        factor_carga = 1.0 + 0.01 * self.peso_carga
        consumo = distancia * 0.5 * factor_carga
        self.energia = max(0.0, self.energia - consumo)
        self._historial_energia.append(self.energia)
        if self.energia <= 0:
            self.status = RobotStatus.SIN_ENERGIA
        return consumo

    def mover_a(self, nueva_posicion: Posicion) -> None:
        """Mueve el robot a una nueva posición, actualizando energía.

        Parameters
        ----------
        nueva_posicion : Posicion
            Coordenadas (x, y) del siguiente punto.
        """
        dist = float(np.hypot(
            nueva_posicion[0] - self.posicion[0],
            nueva_posicion[1] - self.posicion[1],
        ))
        if dist > self.velocidad_max:
            # Limitar al paso máximo en la dirección del movimiento
            dx = nueva_posicion[0] - self.posicion[0]
            dy = nueva_posicion[1] - self.posicion[1]
            factor = self.velocidad_max / dist
            nueva_posicion = (
                self.posicion[0] + dx * factor,
                self.posicion[1] + dy * factor,
            )
            dist = self.velocidad_max

        self.consumir_energia(dist)
        self.posicion = nueva_posicion
        self.status = RobotStatus.EN_RUTA

        # Verificar si ya llegó
        if self.distancia_a_destino < 0.5:
            self.status = RobotStatus.LLEGADO

    def asignar_ruta(self, ruta: List[Posicion]) -> None:
        """Asigna una ruta planificada al robot.

        Parameters
        ----------
        ruta : List[Posicion]
            Lista ordenada de waypoints.
        """
        self.ruta = list(ruta)
        self._indice_actual = 0
        self.status = RobotStatus.EN_RUTA

    def ejecutar_paso(self) -> bool:
        """Ejecuta un paso de la ruta asignada.

        Returns
        -------
        bool
            True si se realizó un movimiento, False si la ruta ha terminado.
        """
        if not self.ruta or not self.puede_operar:
            return False

        idx = getattr(self, "_indice_actual", 0)
        if idx >= len(self.ruta):
            self.status = RobotStatus.LLEGADO
            return False

        self.mover_a(self.ruta[idx])
        self._indice_actual = idx + 1
        return True

    def reset(self) -> None:
        """Reinicia el robot a estado IDLE conservando posición y destino."""
        self.status = RobotStatus.IDLE
        self.ruta = []
        self._indice_actual = 0

    # -- Utilidades privadas --------------------------------------------------

    @staticmethod
    def _distancia_ruta(ruta: List[Posicion]) -> float:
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

    def __repr__(self) -> str:
        return (
            f"Robot(id={self.robot_id!r}, pos={self.posicion}, "
            f"dest={self.destino}, energia={self.energia:.1f}%, "
            f"status={self.status.name})"
        )


# ---------------------------------------------------------------------------
# Fábricas auxiliares
# ---------------------------------------------------------------------------
def crear_enjambre(
    n: int,
    area: Tuple[float, float] = (100.0, 100.0),
    energia_rango: Tuple[float, float] = (60.0, 100.0),
    seed: int | None = None,
) -> List[Robot]:
    """Crea un enjambre de *n* robots con posiciones y destinos aleatorios.

    Parameters
    ----------
    n : int
        Número de robots (soporta 50-200).
    area : tuple
        Tamaño del plano de trabajo (ancho, alto).
    energia_rango : tuple
        Rango de energía inicial (min, max).
    seed : int, optional
        Semilla para reproducibilidad.

    Returns
    -------
    List[Robot]
        Lista de robots inicializados.
    """
    rng = np.random.default_rng(seed)
    robots: List[Robot] = []
    for i in range(n):
        pos = (float(rng.uniform(0, area[0])), float(rng.uniform(0, area[1])))
        dest = (float(rng.uniform(0, area[0])), float(rng.uniform(0, area[1])))
        energia = float(rng.uniform(energia_rango[0], energia_rango[1]))
        robots.append(Robot(
            robot_id=f"R-{i:04d}",
            posicion=pos,
            destino=dest,
            energia=energia,
            velocidad_max=float(rng.uniform(1.5, 3.0)),
            peso_carga=float(rng.uniform(0, 20)),
        ))
    return robots


def crear_obstaculos_aleatorios(
    n: int,
    area: Tuple[float, float] = (100.0, 100.0),
    tamano_max: float = 8.0,
    seed: int | None = None,
) -> List[Obstaculo]:
    """Genera obstáculos rectangulares aleatorios en el plano de trabajo.

    Parameters
    ----------
    n : int
        Número de obstáculos a generar.
    area : tuple
        Tamaño del plano de trabajo.
    tamano_max : float
        Tamaño máximo de cada obstáculo.
    seed : int, optional
        Semilla para reproducibilidad.

    Returns
    -------
    List[Obstaculo]
        Lista de obstáculos.
    """
    rng = np.random.default_rng(seed)
    obstaculos: List[Obstaculo] = []
    for _ in range(n):
        x = float(rng.uniform(5, area[0] - tamano_max - 5))
        y = float(rng.uniform(5, area[1] - tamano_max - 5))
        w = float(rng.uniform(2, tamano_max))
        h = float(rng.uniform(2, tamano_max))
        obstaculos.append(Obstaculo(x_min=x, y_min=y, x_max=x + w, y_max=y + h))
    return obstaculos
