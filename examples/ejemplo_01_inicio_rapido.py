"""
Ejemplo 1: Inicio Rápido — 50 robots con A*
=============================================

Demuestra el uso básico del planificador con 50 robots
y planificación puramente clásica (A*).

Autor: Diego Eduardo Martinez Cruz

Uso:
    python -m examples.ejemplo_01_inicio_rapido
"""

from __future__ import annotations

import sys
import os

# Asegurar que el módulo src esté en el path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from qspp import QuantumSwarmPathPlanner, visualizar, visualizar_metricas
from qspp.core.robot import crear_enjambre, crear_obstaculos_aleatorios
from qspp.analysis.metrics import CalculadorMetricas


def main() -> None:
    """Ejecuta el ejemplo de inicio rápido."""
    print("=" * 60)
    print("  QSPP — Ejemplo 1: Inicio Rápido (50 robots, A*)")
    print("  Autor: Diego Eduardo Martinez Cruz")
    print("=" * 60)

    # ── 1. Crear entorno ───────────────────────────────────────────
    print("\n📦 Creando entorno...")
    robots = crear_enjambre(50, area=(100.0, 100.0), seed=42)
    obstaculos = crear_obstaculos_aleatorios(15, area=(100.0, 100.0), seed=42)

    print(f"   ✓ {len(robots)} robots creados")
    print(f"   ✓ {len(obstaculos)} obstáculos generados")

    # ── 2. Planificar rutas ────────────────────────────────────────
    planner = QuantumSwarmPathPlanner(
        num_robots=50,
        area=(100.0, 100.0),
        resolucion_grid=2.0,
        seed=42,
    )

    resultado = planner.planificar_rutas(
        robots=robots,
        obstaculos=obstaculos,
        usar_quantum=False,  # Solo A* para este ejemplo
        verbose=True,
    )

    # ── 3. Métricas ───────────────────────────────────────────────
    print("\n📊 Calculando métricas...")
    calc = CalculadorMetricas(obstaculos=obstaculos)
    metricas = calc.calcular_metricas_enjambre(
        robots=robots,
        rutas=resultado.rutas,
        metodos=resultado.metodo_usado,
        tiempo_planificacion=resultado.tiempo_total,
    )
    print(metricas.tabla_resumen())

    # ── 4. Visualización ──────────────────────────────────────────
    print("\n🎨 Generando visualización...")
    fig_rutas = visualizar(
        robots=robots,
        rutas=resultado.rutas,
        obstaculos=obstaculos,
        metodos=resultado.metodo_usado,
        titulo="QSPP — 50 Robots con A*",
        guardar="output/ejemplo_01_rutas.png",
    )

    fig_metricas = visualizar_metricas(
        metricas=metricas,
        titulo="Métricas — 50 Robots con A*",
        guardar="output/ejemplo_01_metricas.png",
    )

    print("\n✅ Ejemplo completado.")
    print("   Imágenes guardadas en output/")

    import matplotlib.pyplot as plt
    plt.show()


if __name__ == "__main__":
    os.makedirs("output", exist_ok=True)
    main()
