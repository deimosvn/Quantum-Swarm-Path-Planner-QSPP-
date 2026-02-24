"""
Ejemplo 3: Escalabilidad — 200 robots con entorno denso
========================================================

Demuestra la capacidad del planificador para manejar 200 robots
simultáneamente con muchos obstáculos.

Autor: Diego Eduardo Martinez Cruz

Uso:
    python -m examples.ejemplo_03_escalabilidad
"""

from __future__ import annotations

import sys
import os
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from qspp import QuantumSwarmPathPlanner, visualizar, visualizar_metricas
from qspp.core.robot import crear_enjambre, crear_obstaculos_aleatorios
from qspp.analysis.metrics import CalculadorMetricas
from qspp.analysis.visualization import visualizar_energia_enjambre


def main() -> None:
    """Ejecuta el test de escalabilidad con 200 robots."""
    print("=" * 60)
    print("  QSPP — Ejemplo 3: Escalabilidad (200 robots)")
    print("  Autor: Diego Eduardo Martinez Cruz")
    print("=" * 60)

    # ── Configuración de escalas ───────────────────────────────────
    escalas = [50, 100, 200]
    resultados_escala = {}

    for n_robots in escalas:
        print(f"\n{'─' * 50}")
        print(f"  Escala: {n_robots} robots")
        print(f"{'─' * 50}")

        # Crear entorno
        area = (150.0, 150.0) if n_robots > 100 else (100.0, 100.0)
        robots = crear_enjambre(n_robots, area=area, seed=n_robots)
        n_obs = min(30, n_robots // 5)
        obstaculos = crear_obstaculos_aleatorios(n_obs, area=area, seed=n_robots)

        # Planificar
        planner = QuantumSwarmPathPlanner(
            num_robots=n_robots,
            area=area,
            resolucion_grid=2.5,
            seed=42,
        )

        t_inicio = time.perf_counter()
        resultado = planner.planificar_rutas(
            robots, obstaculos,
            usar_quantum=False,
            verbose=False,
        )
        t_total = time.perf_counter() - t_inicio

        # Métricas
        calc = CalculadorMetricas(obstaculos=obstaculos)
        metricas = calc.calcular_metricas_enjambre(
            robots, resultado.rutas, resultado.metodo_usado, t_total,
        )

        resultados_escala[n_robots] = {
            "robots": robots,
            "obstaculos": obstaculos,
            "resultado": resultado,
            "metricas": metricas,
            "area": area,
        }

        print(f"  ✓ Tasa de éxito:     {metricas.tasa_exito:.1%}")
        print(f"  ✓ Distancia media:   {metricas.distancia_media:.1f}")
        print(f"  ✓ Eficiencia media:  {metricas.eficiencia_media:.2%}")
        print(f"  ✓ Colisiones obs.:   {metricas.colisiones_totales}")
        print(f"  ✓ Colisiones robots: {metricas.colisiones_entre_robots}")
        print(f"  ✓ Tiempo total:      {t_total:.3f}s")
        print(f"  ✓ Tiempo/robot:      {t_total / n_robots * 1000:.1f}ms")

    # ── Tabla comparativa ──────────────────────────────────────────
    print(f"\n{'=' * 70}")
    print("  TABLA COMPARATIVA DE ESCALABILIDAD")
    print(f"{'=' * 70}")
    print(f"  {'Robots':>8} │ {'Éxito':>8} │ {'Dist. μ':>10} │ {'Efic. μ':>8} │ {'Tiempo':>10} │ {'ms/robot':>8}")
    print(f"  {'─' * 8}─┼─{'─' * 8}─┼─{'─' * 10}─┼─{'─' * 8}─┼─{'─' * 10}─┼─{'─' * 8}")
    for n, data in resultados_escala.items():
        m = data["metricas"]
        t = m.tiempo_planificacion
        print(f"  {n:>8} │ {m.tasa_exito:>7.1%} │ {m.distancia_media:>10.1f} │ "
              f"{m.eficiencia_media:>7.2%} │ {t:>9.3f}s │ {t / n * 1000:>7.1f}")
    print(f"{'=' * 70}")

    # ── Visualización del escenario más grande ─────────────────────
    print("\n🎨 Generando visualizaciones del escenario de 200 robots...")
    data_200 = resultados_escala[200]

    visualizar(
        data_200["robots"], data_200["resultado"].rutas,
        data_200["obstaculos"], data_200["resultado"].metodo_usado,
        area=data_200["area"],
        titulo="QSPP — 200 Robots: Test de Escalabilidad",
        mostrar_ids=False,
        guardar="output/ejemplo_03_200_robots.png",
    )

    visualizar_metricas(
        data_200["metricas"],
        titulo="Métricas — 200 Robots",
        guardar="output/ejemplo_03_metricas_200.png",
    )

    visualizar_energia_enjambre(
        data_200["robots"],
        titulo="Mapa de Energía — 200 Robots",
        area=data_200["area"],
        guardar="output/ejemplo_03_energia_200.png",
    )

    print("\n✅ Ejemplo completado.  Imágenes en output/")

    import matplotlib.pyplot as plt
    plt.show()


if __name__ == "__main__":
    os.makedirs("output", exist_ok=True)
    main()
