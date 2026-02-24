"""
qspp.quantum.optimizer
======================

Optimizador de parámetros QAOA usando COBYLA con soporte de
ejecución en simulador Aer y decodificación de resultados.

Autor: Diego Eduardo Martinez Cruz
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize

try:
    from qiskit import QuantumCircuit, transpile
    from qiskit_aer import AerSimulator
    QISKIT_DISPONIBLE = True
except ImportError:
    QISKIT_DISPONIBLE = False

from qspp.quantum.qaoa import CircuitoQAOA, QUBITS_POR_ROBOT

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Resultado de optimización
# ---------------------------------------------------------------------------
@dataclass
class ResultadoOptimizacion:
    """Resultado de la optimización cuántica QAOA.

    Attributes
    ----------
    parametros_optimos : np.ndarray
        Parámetros γ y β óptimos encontrados.
    valor_optimo : float
        Valor mínimo de la función de coste.
    conteos : Dict[str, int]
        Conteos de las mediciones del circuito óptimo.
    solucion_binaria : str
        Cadena binaria de la solución más probable.
    waypoints_por_robot : Dict[int, int]
        Índice de waypoint asignado a cada robot.
    iteraciones : int
        Número de iteraciones del optimizador.
    tiempo_total : float
        Tiempo total de optimización en segundos.
    historial_coste : List[float]
        Historial de la función de coste por iteración.
    exitoso : bool
        Indica si la optimización convergió satisfactoriamente.
    """

    parametros_optimos: np.ndarray
    valor_optimo: float
    conteos: Dict[str, int]
    solucion_binaria: str
    waypoints_por_robot: Dict[int, int]
    iteraciones: int
    tiempo_total: float
    historial_coste: List[float] = field(default_factory=list)
    exitoso: bool = True


# ---------------------------------------------------------------------------
# Optimizador QAOA
# ---------------------------------------------------------------------------
class OptimizadorQAOA:
    """Optimizador variacional para circuitos QAOA aplicados a
    planificación de rutas de enjambres.

    Utiliza COBYLA (Constrained Optimization BY Linear Approximation)
    como optimizador clásico por su robustez con funciones de coste
    ruidosas propias de simuladores cuánticos.

    Parameters
    ----------
    circuito_qaoa : CircuitoQAOA
        Circuito QAOA parametrizado.
    n_shots : int
        Número de mediciones por evaluación (default: 2048).
    max_iter : int
        Máximo de iteraciones COBYLA (default: 200).
    tol : float
        Tolerancia de convergencia (default: 1e-4).
    backend : str
        Backend de Qiskit Aer a usar.
    seed_simulador : int, optional
        Semilla para reproducibilidad del simulador.
    """

    def __init__(
        self,
        circuito_qaoa: CircuitoQAOA,
        n_shots: int = 2048,
        max_iter: int = 200,
        tol: float = 1e-4,
        backend: str = "aer_simulator",
        seed_simulador: int | None = 42,
    ) -> None:
        if not QISKIT_DISPONIBLE:
            raise ImportError("Qiskit Aer no está instalado.")

        self.circuito_qaoa = circuito_qaoa
        self.n_shots = n_shots
        self.max_iter = max_iter
        self.tol = tol
        self.seed_simulador = seed_simulador

        # Configurar simulador
        self.simulador = AerSimulator(method="statevector")
        if seed_simulador is not None:
            self.simulador.set_options(seed_simulator=seed_simulador)

        self._historial_coste: List[float] = []
        self._n_evaluaciones: int = 0

        logger.info(
            "OptimizadorQAOA configurado: shots=%d, max_iter=%d, tol=%s",
            n_shots, max_iter, tol,
        )

    # -- Método principal ----------------------------------------------------

    def optimizar(
        self,
        parametros_iniciales: np.ndarray | None = None,
        seed: int | None = None,
        callback: Optional[Callable[[np.ndarray], None]] = None,
    ) -> ResultadoOptimizacion:
        """Ejecuta la optimización COBYLA del circuito QAOA.

        Parameters
        ----------
        parametros_iniciales : np.ndarray, optional
            Valores iniciales.  Si no se dan, se generan aleatoriamente.
        seed : int, optional
            Semilla para parámetros iniciales.
        callback : callable, optional
            Función invocada después de cada iteración.

        Returns
        -------
        ResultadoOptimizacion
            Resultado completo de la optimización.
        """
        self._historial_coste.clear()
        self._n_evaluaciones = 0

        if parametros_iniciales is None:
            parametros_iniciales = self.circuito_qaoa.obtener_parametros_iniciales(seed)

        logger.info("Iniciando optimización COBYLA con %d parámetros...",
                     len(parametros_iniciales))
        t_inicio = time.perf_counter()

        def _callback_cobyla(xk: np.ndarray) -> None:
            if callback:
                callback(xk)

        try:
            resultado_scipy = minimize(
                fun=self._funcion_coste,
                x0=parametros_iniciales,
                method="COBYLA",
                options={
                    "maxiter": self.max_iter,
                    "rhobeg": 0.5,
                    "catol": self.tol,
                },
                callback=_callback_cobyla,
            )
            exito = resultado_scipy.success
            params_opt = resultado_scipy.x
            valor_opt = resultado_scipy.fun
            n_iter = resultado_scipy.nfev

        except Exception as exc:
            logger.error("Optimización fallida: %s", exc)
            return ResultadoOptimizacion(
                parametros_optimos=parametros_iniciales,
                valor_optimo=float("inf"),
                conteos={},
                solucion_binaria="",
                waypoints_por_robot={},
                iteraciones=self._n_evaluaciones,
                tiempo_total=time.perf_counter() - t_inicio,
                historial_coste=list(self._historial_coste),
                exitoso=False,
            )

        t_total = time.perf_counter() - t_inicio

        # Medición final con parámetros óptimos
        conteos = self._ejecutar_circuito(params_opt)
        solucion = max(conteos, key=conteos.get) if conteos else ""
        waypoints = self._decodificar_solucion(solucion)

        logger.info(
            "Optimización completada: valor=%.4f, iter=%d, tiempo=%.2fs, éxito=%s",
            valor_opt, n_iter, t_total, exito,
        )

        return ResultadoOptimizacion(
            parametros_optimos=params_opt,
            valor_optimo=valor_opt,
            conteos=conteos,
            solucion_binaria=solucion,
            waypoints_por_robot=waypoints,
            iteraciones=n_iter,
            tiempo_total=t_total,
            historial_coste=list(self._historial_coste),
            exitoso=exito,
        )

    # -- Funciones internas --------------------------------------------------

    def _funcion_coste(self, parametros: np.ndarray) -> float:
        """Evalúa la función de coste ejecutando el circuito.

        Calcula el valor esperado del Hamiltoniano de coste a partir
        de las mediciones del circuito parametrizado.
        """
        self._n_evaluaciones += 1
        conteos = self._ejecutar_circuito(parametros)

        if not conteos:
            return float("inf")

        # Calcular valor esperado
        valor_esperado = 0.0
        total_shots = sum(conteos.values())
        coefs = self.circuito_qaoa.coeficientes

        for bitstring, count in conteos.items():
            prob = count / total_shots
            energia = self._calcular_energia_bitstring(bitstring, coefs)
            valor_esperado += prob * energia

        self._historial_coste.append(valor_esperado)

        if self._n_evaluaciones % 20 == 0:
            logger.debug(
                "Evaluación #%d: coste=%.4f", self._n_evaluaciones, valor_esperado
            )

        return valor_esperado

    def _ejecutar_circuito(self, parametros: np.ndarray) -> Dict[str, int]:
        """Ejecuta el circuito con parámetros dados en el simulador."""
        try:
            qc_bound = self.circuito_qaoa.bind_parametros(parametros)
            qc_transpiled = transpile(qc_bound, self.simulador)
            job = self.simulador.run(qc_transpiled, shots=self.n_shots)
            resultado = job.result()
            return resultado.get_counts()
        except Exception as exc:
            logger.warning("Error ejecutando circuito: %s", exc)
            return {}

    @staticmethod
    def _calcular_energia_bitstring(
        bitstring: str,
        coeficientes: Dict[str, float],
    ) -> float:
        """Calcula la energía de un bitstring dado el Hamiltoniano."""
        bits = [int(b) for b in bitstring[::-1]]  # LSB first
        energia = 0.0

        for key, coef in coeficientes.items():
            if key.startswith("ZZ_"):
                parts = key.split("_")
                q1, q2 = int(parts[1]), int(parts[2])
                if q1 < len(bits) and q2 < len(bits):
                    # σ_z = 1 - 2*bit
                    sz1 = 1 - 2 * bits[q1]
                    sz2 = 1 - 2 * bits[q2]
                    energia += coef * sz1 * sz2
            elif key.startswith("Z_"):
                q = int(key.split("_")[1])
                if q < len(bits):
                    sz = 1 - 2 * bits[q]
                    energia += coef * sz

        return energia

    def _decodificar_solucion(self, bitstring: str) -> Dict[int, int]:
        """Decodifica un bitstring en waypoints por robot.

        Cada grupo de QUBITS_POR_ROBOT bits codifica el índice
        del waypoint seleccionado para ese robot.
        """
        if not bitstring:
            return {}

        bits = bitstring[::-1]  # LSB first
        waypoints: Dict[int, int] = {}

        for r in range(self.circuito_qaoa.n_robots):
            inicio = r * QUBITS_POR_ROBOT
            fin = inicio + QUBITS_POR_ROBOT
            if fin <= len(bits):
                segmento = bits[inicio:fin]
                waypoints[r] = int(segmento, 2)

        return waypoints
