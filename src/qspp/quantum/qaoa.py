"""
qspp.quantum.qaoa
=================

Construcción de circuitos QAOA para la optimización de rutas
de enjambres robóticos.  Cada robot se codifica con 8 qubits que
representan la discretización de sus posibles waypoints.

Autor: Diego Eduardo Martinez Cruz
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter, ParameterVector
    QISKIT_DISPONIBLE = True
except ImportError:
    QISKIT_DISPONIBLE = False

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------
QUBITS_POR_ROBOT: int = 8
"""Número de qubits asignados a cada robot (2^8 = 256 waypoints posibles)."""

CAPAS_MIN: int = 5
CAPAS_MAX: int = 10
CAPAS_DEFAULT: int = 6
"""Rango válido de capas QAOA (profundidad del circuito)."""


# ---------------------------------------------------------------------------
# Hamiltoniano de coste
# ---------------------------------------------------------------------------
def construir_hamiltoniano_coste(
    n_robots: int,
    distancias: np.ndarray,
    penalizacion_colision: float = 10.0,
    penalizacion_energia: float = 5.0,
    energias: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Construye los coeficientes del Hamiltoniano de coste QUBO.

    El Hamiltoniano combina tres términos:
    - **Distancia**: Minimiza la distancia total recorrida.
    - **Colisiones**: Penaliza rutas cercanas entre robots distintos.
    - **Energía**: Penaliza rutas que exceden la energía disponible.

    Parameters
    ----------
    n_robots : int
        Número de robots.
    distancias : np.ndarray
        Matriz de distancias (n_robots × n_waypoints).
    penalizacion_colision : float
        Factor de penalización por proximidad entre robots.
    penalizacion_energia : float
        Factor de penalización por exceso de consumo energético.
    energias : np.ndarray, optional
        Vector de energías disponibles por robot.

    Returns
    -------
    Dict[str, float]
        Coeficientes del Hamiltoniano: clave = etiqueta del término,
        valor = coeficiente numérico.
    """
    n_qubits = n_robots * QUBITS_POR_ROBOT
    coeficientes: Dict[str, float] = {}

    # Término de distancia (diagonal)
    for r in range(n_robots):
        base_qubit = r * QUBITS_POR_ROBOT
        for q in range(QUBITS_POR_ROBOT):
            idx = base_qubit + q
            peso_distancia = float(distancias[r, q % distancias.shape[1]])
            coeficientes[f"Z_{idx}"] = peso_distancia

    # Término de colisión (interacciones ZZ entre robots vecinos)
    for r1 in range(n_robots):
        for r2 in range(r1 + 1, min(r1 + 4, n_robots)):
            for q in range(QUBITS_POR_ROBOT):
                idx1 = r1 * QUBITS_POR_ROBOT + q
                idx2 = r2 * QUBITS_POR_ROBOT + q
                coeficientes[f"ZZ_{idx1}_{idx2}"] = penalizacion_colision / (r2 - r1)

    # Término de energía
    if energias is not None:
        for r in range(n_robots):
            factor_energia = max(0.0, 1.0 - energias[r] / 100.0)
            base_qubit = r * QUBITS_POR_ROBOT
            for q in range(QUBITS_POR_ROBOT):
                key = f"Z_{base_qubit + q}"
                coeficientes[key] = coeficientes.get(key, 0.0) + (
                    penalizacion_energia * factor_energia
                )

    logger.info(
        "Hamiltoniano construido: %d robots, %d qubits, %d términos",
        n_robots, n_qubits, len(coeficientes),
    )
    return coeficientes


# ---------------------------------------------------------------------------
# Circuito QAOA
# ---------------------------------------------------------------------------
class CircuitoQAOA:
    """Construye y gestiona el circuito QAOA para planificación de rutas.

    Parameters
    ----------
    n_robots : int
        Número de robots a optimizar (máx ~25 por lote en simulador).
    n_capas : int
        Profundidad del circuito QAOA (5-10 recomendado).
    coeficientes : Dict[str, float]
        Coeficientes del Hamiltoniano de coste.
    """

    def __init__(
        self,
        n_robots: int,
        n_capas: int = CAPAS_DEFAULT,
        coeficientes: Optional[Dict[str, float]] = None,
    ) -> None:
        if not QISKIT_DISPONIBLE:
            raise ImportError(
                "Qiskit no está instalado.  Ejecute: pip install qiskit qiskit-aer"
            )

        if not CAPAS_MIN <= n_capas <= CAPAS_MAX:
            raise ValueError(
                f"n_capas debe estar en [{CAPAS_MIN}, {CAPAS_MAX}], recibido: {n_capas}"
            )

        self.n_robots = n_robots
        self.n_qubits = n_robots * QUBITS_POR_ROBOT
        self.n_capas = n_capas
        self.coeficientes = coeficientes or {}

        # Parámetros variacionales
        self.gamma = ParameterVector("γ", n_capas)
        self.beta = ParameterVector("β", n_capas)

        self._circuito: Optional[QuantumCircuit] = None
        logger.info(
            "CircuitoQAOA creado: %d robots, %d qubits, %d capas",
            n_robots, self.n_qubits, n_capas,
        )

    # -- Construcción del circuito -------------------------------------------

    def construir(self) -> QuantumCircuit:
        """Construye el circuito QAOA completo.

        Returns
        -------
        QuantumCircuit
            Circuito Qiskit parametrizado listo para optimización.
        """
        qc = QuantumCircuit(self.n_qubits, name="QAOA_QSPP")

        # Estado inicial: superposición uniforme
        qc.h(range(self.n_qubits))
        qc.barrier()

        for p in range(self.n_capas):
            self._capa_coste(qc, self.gamma[p])
            qc.barrier()
            self._capa_mezcla(qc, self.beta[p])
            qc.barrier()

        # Medición
        qc.measure_all()

        self._circuito = qc
        logger.info(
            "Circuito construido: profundidad=%d, puertas=%d",
            qc.depth(), qc.size(),
        )
        return qc

    def _capa_coste(self, qc: QuantumCircuit, gamma: Parameter) -> None:
        """Aplica la capa del operador de coste U(C, γ).

        Incluye rotaciones RZ (términos Z) y puertas CNOT-RZ-CNOT
        (términos ZZ).
        """
        # Términos Z individuales
        for key, coef in self.coeficientes.items():
            if key.startswith("Z_") and not key.startswith("ZZ_"):
                qubit = int(key.split("_")[1])
                if qubit < self.n_qubits:
                    qc.rz(2 * gamma * coef, qubit)

        # Términos ZZ (interacciones)
        for key, coef in self.coeficientes.items():
            if key.startswith("ZZ_"):
                parts = key.split("_")
                q1, q2 = int(parts[1]), int(parts[2])
                if q1 < self.n_qubits and q2 < self.n_qubits:
                    qc.cx(q1, q2)
                    qc.rz(2 * gamma * coef, q2)
                    qc.cx(q1, q2)

    def _capa_mezcla(self, qc: QuantumCircuit, beta: Parameter) -> None:
        """Aplica la capa del operador de mezcla U(B, β).

        Rotaciones RX en todos los qubits.
        """
        for qubit in range(self.n_qubits):
            qc.rx(2 * beta, qubit)

    # -- Utilidades -----------------------------------------------------------

    @property
    def circuito(self) -> QuantumCircuit:
        """Retorna el circuito construido o lo construye si no existe."""
        if self._circuito is None:
            return self.construir()
        return self._circuito

    @property
    def num_parametros(self) -> int:
        """Número total de parámetros variacionales."""
        return 2 * self.n_capas

    def obtener_parametros_iniciales(self, seed: int | None = None) -> np.ndarray:
        """Genera parámetros iniciales aleatorios para el optimizador.

        Returns
        -------
        np.ndarray
            Vector de parámetros [γ_1, ..., γ_p, β_1, ..., β_p].
        """
        rng = np.random.default_rng(seed)
        gammas = rng.uniform(0, 2 * np.pi, self.n_capas)
        betas = rng.uniform(0, np.pi, self.n_capas)
        return np.concatenate([gammas, betas])

    def bind_parametros(self, parametros: np.ndarray) -> QuantumCircuit:
        """Asigna valores numéricos a los parámetros del circuito.

        Parameters
        ----------
        parametros : np.ndarray
            Vector de valores [γ_1, ..., γ_p, β_1, ..., β_p].

        Returns
        -------
        QuantumCircuit
            Circuito con parámetros asignados.
        """
        if len(parametros) != self.num_parametros:
            raise ValueError(
                f"Se esperaban {self.num_parametros} parámetros, "
                f"recibido {len(parametros)}"
            )
        param_dict = {}
        for i in range(self.n_capas):
            param_dict[self.gamma[i]] = parametros[i]
            param_dict[self.beta[i]] = parametros[self.n_capas + i]

        return self.circuito.assign_parameters(param_dict)

    def info(self) -> Dict[str, int | str]:
        """Resumen informativo del circuito."""
        circ = self.circuito
        return {
            "n_robots": self.n_robots,
            "n_qubits": self.n_qubits,
            "n_capas": self.n_capas,
            "profundidad": circ.depth(),
            "n_puertas": circ.size(),
            "n_parametros": self.num_parametros,
        }
