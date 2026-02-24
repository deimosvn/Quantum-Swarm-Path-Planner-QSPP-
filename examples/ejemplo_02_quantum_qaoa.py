"""
Ejemplo 2: Optimización Cuántica QAOA
======================================

Demuestra el uso del circuito QAOA con Qiskit para optimizar
rutas de un lote de robots.  Incluye visualización de convergencia.

Autor: Diego Eduardo Martinez Cruz

Uso:
    python -m examples.ejemplo_02_quantum_qaoa

Requisitos:
    pip install qiskit qiskit-aer
"""

from __future__ import annotations

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np


def main() -> None:
    """Ejecuta el ejemplo de optimización cuántica QAOA."""
    print("=" * 60)
    print("  QSPP — Ejemplo 2: Optimización Cuántica QAOA")
    print("  Autor: Diego Eduardo Martinez Cruz")
    print("=" * 60)

    # Verificar disponibilidad de Qiskit
    try:
        from qiskit import QuantumCircuit
        from qiskit_aer import AerSimulator
        print("\n✓ Qiskit disponible")
    except ImportError:
        print("\n✗ Qiskit no instalado.  Ejecute:")
        print("    pip install qiskit qiskit-aer qiskit-algorithms")
        print("\n  Ejecutando demo con datos simulados...")
        _demo_sin_qiskit()
        return

    from qspp import QuantumSwarmPathPlanner, visualizar, visualizar_metricas
    from qspp.core.robot import crear_enjambre, crear_obstaculos_aleatorios
    from qspp.quantum.qaoa import CircuitoQAOA, construir_hamiltoniano_coste
    from qspp.quantum.optimizer import OptimizadorQAOA
    from qspp.analysis.visualization import visualizar_convergencia
    from qspp.analysis.metrics import CalculadorMetricas

    # ── 1. Crear entorno ───────────────────────────────────────────
    print("\n📦 Creando entorno con 8 robots (lote cuántico)...")
    robots = crear_enjambre(8, area=(80.0, 80.0), seed=123)
    obstaculos = crear_obstaculos_aleatorios(8, area=(80.0, 80.0), seed=123)

    # ── 2. Construir Hamiltoniano ──────────────────────────────────
    print("\n⚛️  Construyendo Hamiltoniano de coste...")
    n = len(robots)
    distancias = np.zeros((n, 8))
    energias = np.array([r.energia for r in robots])

    for i, robot in enumerate(robots):
        dist_base = robot.distancia_a_destino
        for q in range(8):
            angulo = 2 * np.pi * q / 8
            wx = robot.posicion[0] + dist_base * 0.5 * np.cos(angulo)
            wy = robot.posicion[1] + dist_base * 0.5 * np.sin(angulo)
            distancias[i, q] = float(np.hypot(wx - robot.destino[0], wy - robot.destino[1]))

    coeficientes = construir_hamiltoniano_coste(n, distancias, energias=energias)
    print(f"   Términos Z:  {sum(1 for k in coeficientes if k.startswith('Z_'))}")
    print(f"   Términos ZZ: {sum(1 for k in coeficientes if k.startswith('ZZ_'))}")

    # ── 3. Construir circuito QAOA ─────────────────────────────────
    print("\n🔧 Construyendo circuito QAOA...")
    circuito = CircuitoQAOA(n_robots=n, n_capas=6, coeficientes=coeficientes)
    qc = circuito.construir()
    info = circuito.info()
    print(f"   Qubits:       {info['n_qubits']}")
    print(f"   Capas QAOA:   {info['n_capas']}")
    print(f"   Profundidad:  {info['profundidad']}")
    print(f"   Puertas:      {info['n_puertas']}")
    print(f"   Parámetros:   {info['n_parametros']}")

    # ── 4. Optimizar con COBYLA ────────────────────────────────────
    print("\n🚀 Optimizando con COBYLA...")
    optimizador = OptimizadorQAOA(
        circuito_qaoa=circuito,
        n_shots=1024,
        max_iter=80,
        seed_simulador=42,
    )
    resultado_q = optimizador.optimizar(seed=42)

    print(f"\n   Resultado:")
    print(f"   ├─ Valor óptimo:  {resultado_q.valor_optimo:.4f}")
    print(f"   ├─ Iteraciones:   {resultado_q.iteraciones}")
    print(f"   ├─ Tiempo:        {resultado_q.tiempo_total:.2f}s")
    print(f"   ├─ Éxito:         {resultado_q.exitoso}")
    print(f"   └─ Top bitstring: {resultado_q.solucion_binaria[:32]}...")

    # ── 5. Planificación completa (quantum + fallback) ─────────────
    print("\n📐 Planificación completa con fallback A*...")
    planner = QuantumSwarmPathPlanner(
        num_robots=8,
        area=(80.0, 80.0),
        n_capas_qaoa=6,
        max_iter_cobyla=50,
        n_shots=512,
        max_robots_quantum=4,
        seed=42,
    )
    resultado = planner.planificar_rutas(robots, obstaculos, usar_quantum=True)

    # ── 6. Métricas ───────────────────────────────────────────────
    calc = CalculadorMetricas(obstaculos=obstaculos)
    metricas = calc.calcular_metricas_enjambre(
        robots, resultado.rutas, resultado.metodo_usado, resultado.tiempo_total,
    )
    print(metricas.tabla_resumen())

    # ── 7. Visualizaciones ────────────────────────────────────────
    print("\n🎨 Generando visualizaciones...")

    visualizar(
        robots, resultado.rutas, obstaculos, resultado.metodo_usado,
        area=(80.0, 80.0),
        titulo="QSPP — 8 Robots: QAOA + A*",
        guardar="output/ejemplo_02_rutas.png",
    )

    if resultado_q.historial_coste:
        visualizar_convergencia(
            resultado_q.historial_coste,
            titulo="Convergencia QAOA — 8 Robots",
            guardar="output/ejemplo_02_convergencia.png",
        )

    visualizar_metricas(
        metricas,
        titulo="Métricas QAOA — 8 Robots",
        guardar="output/ejemplo_02_metricas.png",
    )

    print("\n✅ Ejemplo completado.")

    import matplotlib.pyplot as plt
    plt.show()


def _demo_sin_qiskit() -> None:
    """Demo con datos simulados cuando Qiskit no está disponible."""
    from qspp import QuantumSwarmPathPlanner, visualizar
    from qspp.core.robot import crear_enjambre, crear_obstaculos_aleatorios

    robots = crear_enjambre(20, seed=42)
    obstaculos = crear_obstaculos_aleatorios(10, seed=42)

    planner = QuantumSwarmPathPlanner(num_robots=20, seed=42)
    resultado = planner.planificar_rutas(
        robots, obstaculos, usar_quantum=False, verbose=True,
    )

    visualizar(
        robots, resultado.rutas, obstaculos, resultado.metodo_usado,
        titulo="QSPP — Demo A* (Qiskit no disponible)",
        guardar="output/ejemplo_02_demo_astar.png",
    )

    import matplotlib.pyplot as plt
    plt.show()


if __name__ == "__main__":
    os.makedirs("output", exist_ok=True)
    main()
