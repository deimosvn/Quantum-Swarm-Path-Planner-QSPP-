"""
tests.test_quantum
==================

Tests para los módulos quantum.qaoa y quantum.optimizer.

Autor: Diego Eduardo Martinez Cruz
"""

from __future__ import annotations

import pytest
import numpy as np

# Marcar todos los tests como quantum
pytestmark = pytest.mark.quantum

try:
    from qspp.quantum.qaoa import (
        CircuitoQAOA,
        QUBITS_POR_ROBOT,
        CAPAS_MIN,
        CAPAS_MAX,
        construir_hamiltoniano_coste,
    )
    from qspp.quantum.optimizer import OptimizadorQAOA, ResultadoOptimizacion
    QISKIT_OK = True
except ImportError:
    QISKIT_OK = False


# ---------------------------------------------------------------------------
# Hamiltoniano de coste
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not QISKIT_OK, reason="Qiskit no instalado")
class TestHamiltoniano:
    """Tests de construcción del Hamiltoniano."""

    def test_coeficientes_basicos(self) -> None:
        distancias = np.random.rand(3, 8)
        coefs = construir_hamiltoniano_coste(3, distancias)
        assert len(coefs) > 0

    def test_coeficientes_con_energia(self) -> None:
        distancias = np.random.rand(2, 8)
        energias = np.array([80.0, 30.0])
        coefs = construir_hamiltoniano_coste(2, distancias, energias=energias)
        assert len(coefs) > 0

    def test_terminos_z_presentes(self) -> None:
        distancias = np.random.rand(2, 8)
        coefs = construir_hamiltoniano_coste(2, distancias)
        z_terms = [k for k in coefs if k.startswith("Z_")]
        assert len(z_terms) > 0

    def test_terminos_zz_presentes(self) -> None:
        distancias = np.random.rand(3, 8)
        coefs = construir_hamiltoniano_coste(3, distancias)
        zz_terms = [k for k in coefs if k.startswith("ZZ_")]
        assert len(zz_terms) > 0


# ---------------------------------------------------------------------------
# Circuito QAOA
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not QISKIT_OK, reason="Qiskit no instalado")
class TestCircuitoQAOA:
    """Tests de construcción del circuito QAOA."""

    def test_creacion(self) -> None:
        c = CircuitoQAOA(n_robots=2, n_capas=5)
        assert c.n_robots == 2
        assert c.n_qubits == 16
        assert c.n_capas == 5

    def test_capas_invalidas(self) -> None:
        with pytest.raises(ValueError):
            CircuitoQAOA(n_robots=1, n_capas=2)  # < CAPAS_MIN
        with pytest.raises(ValueError):
            CircuitoQAOA(n_robots=1, n_capas=15)  # > CAPAS_MAX

    def test_construir_circuito(self) -> None:
        coefs = {"Z_0": 1.0, "Z_1": 0.5, "ZZ_0_1": 2.0}
        c = CircuitoQAOA(n_robots=1, n_capas=5, coeficientes=coefs)
        qc = c.construir()
        assert qc.num_qubits == 8

    def test_num_parametros(self) -> None:
        c = CircuitoQAOA(n_robots=1, n_capas=6)
        assert c.num_parametros == 12  # 2 * 6

    def test_parametros_iniciales(self) -> None:
        c = CircuitoQAOA(n_robots=1, n_capas=6)
        params = c.obtener_parametros_iniciales(seed=42)
        assert len(params) == 12

    def test_bind_parametros(self) -> None:
        coefs = {"Z_0": 1.0}
        c = CircuitoQAOA(n_robots=1, n_capas=5, coeficientes=coefs)
        c.construir()
        params = c.obtener_parametros_iniciales(seed=42)
        qc_bound = c.bind_parametros(params)
        assert qc_bound.num_qubits == 8
        # No debe tener parámetros libres
        assert len(qc_bound.parameters) == 0

    def test_bind_parametros_tamano_incorrecto(self) -> None:
        c = CircuitoQAOA(n_robots=1, n_capas=5)
        c.construir()
        with pytest.raises(ValueError, match="parámetros"):
            c.bind_parametros(np.zeros(3))

    def test_info(self) -> None:
        coefs = {"Z_0": 1.0}
        c = CircuitoQAOA(n_robots=1, n_capas=5, coeficientes=coefs)
        info = c.info()
        assert info["n_robots"] == 1
        assert info["n_qubits"] == 8
        assert info["n_capas"] == 5


# ---------------------------------------------------------------------------
# Optimizador QAOA
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not QISKIT_OK, reason="Qiskit no instalado")
class TestOptimizadorQAOA:
    """Tests del optimizador COBYLA para QAOA."""

    @pytest.fixture
    def circuito_simple(self) -> CircuitoQAOA:
        """Circuito QAOA minimal para tests rápidos."""
        coefs = {"Z_0": 1.0, "Z_1": 0.5, "ZZ_0_1": 2.0}
        c = CircuitoQAOA(n_robots=1, n_capas=5, coeficientes=coefs)
        c.construir()
        return c

    def test_creacion_optimizador(self, circuito_simple: CircuitoQAOA) -> None:
        opt = OptimizadorQAOA(circuito_simple, max_iter=10)
        assert opt.n_shots == 2048
        assert opt.max_iter == 10

    def test_optimizacion_rapida(self, circuito_simple: CircuitoQAOA) -> None:
        """Test de optimización con pocas iteraciones."""
        opt = OptimizadorQAOA(circuito_simple, n_shots=256, max_iter=5)
        resultado = opt.optimizar(seed=42)
        assert isinstance(resultado, ResultadoOptimizacion)
        assert len(resultado.parametros_optimos) == circuito_simple.num_parametros
        assert resultado.iteraciones > 0
        assert resultado.tiempo_total > 0

    def test_resultado_tiene_conteos(self, circuito_simple: CircuitoQAOA) -> None:
        opt = OptimizadorQAOA(circuito_simple, n_shots=256, max_iter=5)
        resultado = opt.optimizar(seed=42)
        assert len(resultado.conteos) > 0

    def test_resultado_tiene_solucion(self, circuito_simple: CircuitoQAOA) -> None:
        opt = OptimizadorQAOA(circuito_simple, n_shots=256, max_iter=5)
        resultado = opt.optimizar(seed=42)
        assert len(resultado.solucion_binaria) > 0
