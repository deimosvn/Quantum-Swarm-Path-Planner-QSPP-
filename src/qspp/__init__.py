"""
Quantum Swarm Path Planner (QSPP)
==================================

Framework de optimización cuántica para planificación de rutas
de enjambres robóticos de 50-200 unidades simultáneas.

Autor: Diego Eduardo Martinez Cruz
Versión: 1.0.0
"""

from qspp.core.robot import Robot, RobotStatus, Obstaculo
from qspp.core.planner import QuantumSwarmPathPlanner
from qspp.analysis.metrics import MetricasRuta
from qspp.analysis.visualization import visualizar, visualizar_metricas

__version__ = "1.0.0"
__author__ = "Diego Eduardo Martinez Cruz"

__all__ = [
    "Robot",
    "RobotStatus",
    "Obstaculo",
    "QuantumSwarmPathPlanner",
    "MetricasRuta",
    "visualizar",
    "visualizar_metricas",
]
