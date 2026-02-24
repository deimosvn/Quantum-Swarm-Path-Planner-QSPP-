"""
Ejemplo 4: Comparación Quantum vs. Clásico
============================================

Compara el rendimiento entre planificación cuántica (QAOA)
y clásica (A*) para distintos tamaños de enjambre.

Autor: Diego Eduardo Martinez Cruz

Uso:
    python -m examples.ejemplo_04_comparacion

Requisitos:
    pip install qiskit qiskit-aer  (opcional para modo quantum)
"""

from __future__ import annotations

import sys
import os
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import matplotlib.pyplot as plt

from qspp import QuantumSwarmPathPlanner, visualizar
from qspp.core.robot import Robot, crear_enjambre, crear_obstaculos_aleatorios
from qspp.analysis.metrics import CalculadorMetricas


def main() -> None:
    """Ejecuta la comparación quantum vs. clásico."""
    print("=" * 60)
    print("  QSPP — Ejemplo 4: Comparación Quantum vs. Clásico")
    print("  Autor: Diego Eduardo Martinez Cruz")
    print("=" * 60)

    # Verificar Qiskit
    try:
        from qiskit import QuantumCircuit
        quantum_ok = True
        print("\n✓ Qiskit disponible — se ejecutará comparación completa")
    except ImportError:
        quantum_ok = False
        print("\n⚠ Qiskit no disponible — se ejecutará solo A* con análisis")

    # ── Parámetros ─────────────────────────────────────────────────
    tamanos = [10, 20, 40]
    seed = 42
    area = (100.0, 100.0)
    n_obstaculos = 12

    resultados_quantum = {}
    resultados_clasico = {}

    obstaculos = crear_obstaculos_aleatorios(n_obstaculos, area=area, seed=seed)

    for n in tamanos:
        print(f"\n{'─' * 50}")
        print(f"  Enjambre: {n} robots")
        print(f"{'─' * 50}")

        robots_q = crear_enjambre(n, area=area, seed=seed)
        robots_c = crear_enjambre(n, area=area, seed=seed)

        # ── A* clásico ────────────────────────────────────────────
        print(f"  [A*] Planificando...", end=" ")
        planner_c = QuantumSwarmPathPlanner(
            num_robots=n, area=area, seed=seed,
        )
        t0 = time.perf_counter()
        res_c = planner_c.planificar_rutas(
            robots_c, obstaculos, usar_quantum=False, verbose=False,
        )
        t_c = time.perf_counter() - t0

        calc_c = CalculadorMetricas(obstaculos=obstaculos)
        met_c = calc_c.calcular_metricas_enjambre(
            robots_c, res_c.rutas, res_c.metodo_usado, t_c,
        )
        resultados_clasico[n] = {"resultado": res_c, "metricas": met_c, "tiempo": t_c}
        print(f"OK ({t_c:.3f}s, efic={met_c.eficiencia_media:.2%})")

        # ── QAOA quantum ──────────────────────────────────────────
        if quantum_ok:
            print(f"  [QAOA] Planificando...", end=" ")
            planner_q = QuantumSwarmPathPlanner(
                num_robots=n, area=area,
                n_capas_qaoa=5,
                max_iter_cobyla=30,
                n_shots=512,
                max_robots_quantum=5,
                seed=seed,
            )
            t0 = time.perf_counter()
            res_q = planner_q.planificar_rutas(
                robots_q, obstaculos, usar_quantum=True, verbose=False,
            )
            t_q = time.perf_counter() - t0

            calc_q = CalculadorMetricas(obstaculos=obstaculos)
            met_q = calc_q.calcular_metricas_enjambre(
                robots_q, res_q.rutas, res_q.metodo_usado, t_q,
            )
            resultados_quantum[n] = {"resultado": res_q, "metricas": met_q, "tiempo": t_q}
            print(f"OK ({t_q:.3f}s, efic={met_q.eficiencia_media:.2%}, "
                  f"q={res_q.robots_quantum_exitosos})")

    # ── Tabla comparativa ──────────────────────────────────────────
    print(f"\n{'=' * 80}")
    print("  COMPARACIÓN: QUANTUM (QAOA) vs. CLÁSICO (A*)")
    print(f"{'=' * 80}")

    header = f"  {'N':>4} │ {'Método':>8} │ {'Éxito':>7} │ {'Eficiencia':>10} │ {'Dist. μ':>9} │ {'Tiempo':>8} │ {'Col.':>5}"
    print(header)
    print(f"  {'─' * 4}─┼─{'─' * 8}─┼─{'─' * 7}─┼─{'─' * 10}─┼─{'─' * 9}─┼─{'─' * 8}─┼─{'─' * 5}")

    for n in tamanos:
        mc = resultados_clasico[n]["metricas"]
        tc = resultados_clasico[n]["tiempo"]
        print(f"  {n:>4} │ {'A*':>8} │ {mc.tasa_exito:>6.1%} │ {mc.eficiencia_media:>9.2%} │ "
              f"{mc.distancia_media:>9.1f} │ {tc:>7.3f}s │ {mc.colisiones_totales:>5}")

        if quantum_ok and n in resultados_quantum:
            mq = resultados_quantum[n]["metricas"]
            tq = resultados_quantum[n]["tiempo"]
            print(f"  {n:>4} │ {'QAOA':>8} │ {mq.tasa_exito:>6.1%} │ {mq.eficiencia_media:>9.2%} │ "
                  f"{mq.distancia_media:>9.1f} │ {tq:>7.3f}s │ {mq.colisiones_totales:>5}")
        print(f"  {'─' * 4}─┼─{'─' * 8}─┼─{'─' * 7}─┼─{'─' * 10}─┼─{'─' * 9}─┼─{'─' * 8}─┼─{'─' * 5}")

    print(f"{'=' * 80}")

    # ── Gráficas comparativas ─────────────────────────────────────
    print("\n🎨 Generando gráficas comparativas...")
    _generar_graficas_comparativas(
        tamanos, resultados_clasico, resultados_quantum, quantum_ok,
    )

    # ── Visualización lado a lado del escenario más grande ────────
    n_max = tamanos[-1]
    robots_viz = crear_enjambre(n_max, area=area, seed=seed)
    res_c_max = resultados_clasico[n_max]["resultado"]

    visualizar(
        robots_viz, res_c_max.rutas, obstaculos, res_c_max.metodo_usado,
        titulo=f"QSPP — {n_max} Robots (A*)",
        guardar=f"output/ejemplo_04_astar_{n_max}.png",
    )

    if quantum_ok and n_max in resultados_quantum:
        robots_viz_q = crear_enjambre(n_max, area=area, seed=seed)
        res_q_max = resultados_quantum[n_max]["resultado"]
        visualizar(
            robots_viz_q, res_q_max.rutas, obstaculos, res_q_max.metodo_usado,
            titulo=f"QSPP — {n_max} Robots (QAOA + A*)",
            guardar=f"output/ejemplo_04_quantum_{n_max}.png",
        )

    print("\n✅ Ejemplo completado.  Imágenes en output/")
    plt.show()


def _generar_graficas_comparativas(
    tamanos: list[int],
    clasico: dict,
    quantum: dict,
    quantum_ok: bool,
) -> None:
    """Genera gráficas de barras comparativas."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Comparación Quantum vs. Clásico — QSPP", fontsize=14, fontweight="bold")

    x = np.arange(len(tamanos))
    ancho = 0.35

    # -- Eficiencia --
    ax1 = axes[0]
    efic_c = [clasico[n]["metricas"].eficiencia_media for n in tamanos]
    ax1.bar(x - ancho / 2, efic_c, ancho, color="#58a6ff", label="A*", alpha=0.8)
    if quantum_ok:
        efic_q = [quantum.get(n, {}).get("metricas", clasico[n]["metricas"]).eficiencia_media
                  for n in tamanos]
        ax1.bar(x + ancho / 2, efic_q, ancho, color="#bc8cff", label="QAOA", alpha=0.8)
    ax1.set_ylabel("Eficiencia")
    ax1.set_title("Eficiencia de Rutas")
    ax1.set_xticks(x)
    ax1.set_xticklabels([str(n) for n in tamanos])
    ax1.set_xlabel("Robots")
    ax1.legend()
    ax1.set_ylim(0, 1.1)

    # -- Tiempo --
    ax2 = axes[1]
    tiempo_c = [clasico[n]["tiempo"] for n in tamanos]
    ax2.bar(x - ancho / 2, tiempo_c, ancho, color="#58a6ff", label="A*", alpha=0.8)
    if quantum_ok:
        tiempo_q = [quantum.get(n, {}).get("tiempo", 0) for n in tamanos]
        ax2.bar(x + ancho / 2, tiempo_q, ancho, color="#bc8cff", label="QAOA", alpha=0.8)
    ax2.set_ylabel("Tiempo (s)")
    ax2.set_title("Tiempo de Planificación")
    ax2.set_xticks(x)
    ax2.set_xticklabels([str(n) for n in tamanos])
    ax2.set_xlabel("Robots")
    ax2.legend()

    # -- Colisiones --
    ax3 = axes[2]
    col_c = [clasico[n]["metricas"].colisiones_totales for n in tamanos]
    ax3.bar(x - ancho / 2, col_c, ancho, color="#58a6ff", label="A*", alpha=0.8)
    if quantum_ok:
        col_q = [quantum.get(n, {}).get("metricas", clasico[n]["metricas"]).colisiones_totales
                 for n in tamanos]
        ax3.bar(x + ancho / 2, col_q, ancho, color="#bc8cff", label="QAOA", alpha=0.8)
    ax3.set_ylabel("Colisiones")
    ax3.set_title("Colisiones con Obstáculos")
    ax3.set_xticks(x)
    ax3.set_xticklabels([str(n) for n in tamanos])
    ax3.set_xlabel("Robots")
    ax3.legend()

    plt.tight_layout()
    fig.savefig("output/ejemplo_04_comparacion.png", dpi=150,
                bbox_inches="tight", facecolor=fig.get_facecolor())


if __name__ == "__main__":
    os.makedirs("output", exist_ok=True)
    main()
