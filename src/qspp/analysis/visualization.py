"""
qspp.analysis.visualization
============================

Visualización de rutas, obstáculos, métricas y resultados de
planificación del enjambre robótico.

Autor: Diego Eduardo Martinez Cruz
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.collections import LineCollection
import numpy as np

from qspp.core.robot import Obstaculo, Posicion, Robot
from qspp.analysis.metrics import MetricasEnjambre, MetricasRuta

logger = logging.getLogger(__name__)

# Configuración visual global
plt.rcParams.update({
    "figure.facecolor": "#0d1117",
    "axes.facecolor": "#161b22",
    "axes.edgecolor": "#30363d",
    "axes.labelcolor": "#c9d1d9",
    "xtick.color": "#8b949e",
    "ytick.color": "#8b949e",
    "text.color": "#c9d1d9",
    "grid.color": "#21262d",
    "grid.alpha": 0.5,
    "font.family": "monospace",
    "font.size": 10,
})

# Paleta de colores cuántica
COLORES_ROBOTS = [
    "#58a6ff", "#3fb950", "#f0883e", "#bc8cff",
    "#f778ba", "#79c0ff", "#56d364", "#e3b341",
    "#ff7b72", "#d2a8ff", "#a5d6ff", "#7ee787",
]
COLOR_OBSTACULO = "#da3633"
COLOR_GRID = "#21262d"
COLOR_INICIO = "#3fb950"
COLOR_DESTINO = "#f85149"


# ---------------------------------------------------------------------------
# Visualización principal de rutas
# ---------------------------------------------------------------------------
def visualizar(
    robots: List[Robot],
    rutas: Dict[str, List[Posicion]],
    obstaculos: List[Obstaculo],
    metodos: Optional[Dict[str, str]] = None,
    area: Tuple[float, float] = (100.0, 100.0),
    titulo: str = "Quantum Swarm Path Planner — Rutas del Enjambre",
    mostrar_ids: bool = True,
    mostrar_waypoints: bool = True,
    guardar: Optional[str] = None,
    figsize: Tuple[int, int] = (14, 10),
) -> plt.Figure:
    """Visualiza las rutas planificadas de todos los robots.

    Parameters
    ----------
    robots : List[Robot]
        Lista de robots.
    rutas : Dict[str, List[Posicion]]
        Rutas por robot_id.
    obstaculos : List[Obstaculo]
        Obstáculos del entorno.
    metodos : Dict[str, str], optional
        Método usado por cada robot.
    area : Tuple[float, float]
        Dimensiones del plano.
    titulo : str
        Título de la figura.
    mostrar_ids : bool
        Mostrar etiquetas de robot.
    mostrar_waypoints : bool
        Mostrar puntos intermedios.
    guardar : str, optional
        Ruta de archivo para guardar la imagen.
    figsize : Tuple[int, int]
        Tamaño de la figura.

    Returns
    -------
    plt.Figure
        Figura de matplotlib.
    """
    fig, ax = plt.subplots(1, 1, figsize=figsize)
    ax.set_xlim(-2, area[0] + 2)
    ax.set_ylim(-2, area[1] + 2)
    ax.set_aspect("equal")
    ax.grid(True, linewidth=0.3)
    ax.set_title(titulo, fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel("X (unidades)")
    ax.set_ylabel("Y (unidades)")

    # Dibujar obstáculos
    for ob in obstaculos:
        rect = patches.Rectangle(
            (ob.x_min, ob.y_min),
            ob.x_max - ob.x_min,
            ob.y_max - ob.y_min,
            linewidth=1,
            edgecolor=COLOR_OBSTACULO,
            facecolor=COLOR_OBSTACULO,
            alpha=0.4,
            zorder=2,
        )
        ax.add_patch(rect)

    # Dibujar rutas
    for i, robot in enumerate(robots):
        color = COLORES_ROBOTS[i % len(COLORES_ROBOTS)]
        ruta = rutas.get(robot.robot_id, [])
        metodo = (metodos or {}).get(robot.robot_id, "")

        if len(ruta) >= 2:
            xs = [p[0] for p in ruta]
            ys = [p[1] for p in ruta]

            # Línea de la ruta con gradiente de opacidad
            for j in range(len(xs) - 1):
                alpha = 0.3 + 0.7 * (j / max(1, len(xs) - 2))
                ax.plot(
                    [xs[j], xs[j + 1]], [ys[j], ys[j + 1]],
                    color=color, linewidth=1.5, alpha=alpha, zorder=3,
                )

            # Waypoints intermedios
            if mostrar_waypoints and len(ruta) > 2:
                ax.scatter(
                    xs[1:-1], ys[1:-1],
                    color=color, s=8, alpha=0.5, zorder=4,
                )

        # Origen (triángulo verde)
        ax.scatter(
            robot.posicion[0], robot.posicion[1],
            marker="^", color=COLOR_INICIO, s=60,
            edgecolors="white", linewidths=0.8, zorder=5,
        )
        # Destino (estrella roja)
        ax.scatter(
            robot.destino[0], robot.destino[1],
            marker="*", color=COLOR_DESTINO, s=80,
            edgecolors="white", linewidths=0.5, zorder=5,
        )

        # Etiqueta
        if mostrar_ids and i < 30:  # Limitar para legibilidad
            label = robot.robot_id
            if metodo:
                label += f" ({metodo[0].upper()})"
            ax.annotate(
                label,
                (robot.posicion[0], robot.posicion[1]),
                textcoords="offset points",
                xytext=(5, 5),
                fontsize=6,
                color=color,
                alpha=0.8,
            )

    # Leyenda
    leyenda_elementos = [
        plt.Line2D([0], [0], marker="^", color="w", markerfacecolor=COLOR_INICIO,
                   markersize=10, label="Origen", linestyle="None"),
        plt.Line2D([0], [0], marker="*", color="w", markerfacecolor=COLOR_DESTINO,
                   markersize=12, label="Destino", linestyle="None"),
        patches.Patch(facecolor=COLOR_OBSTACULO, alpha=0.4, label="Obstáculo"),
    ]
    if metodos:
        if "quantum" in metodos.values():
            leyenda_elementos.append(
                plt.Line2D([0], [0], color="#bc8cff", linewidth=2, label="Ruta Quantum")
            )
        if "astar" in metodos.values():
            leyenda_elementos.append(
                plt.Line2D([0], [0], color="#58a6ff", linewidth=2, label="Ruta A*")
            )

    ax.legend(
        handles=leyenda_elementos,
        loc="upper right",
        fontsize=8,
        framealpha=0.8,
        facecolor="#161b22",
        edgecolor="#30363d",
    )

    # Info en esquina
    info_text = f"Robots: {len(robots)} | Obstáculos: {len(obstaculos)}"
    ax.text(
        0.01, 0.01, info_text,
        transform=ax.transAxes, fontsize=8,
        verticalalignment="bottom", color="#8b949e",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#0d1117", alpha=0.8),
    )

    plt.tight_layout()

    if guardar:
        fig.savefig(guardar, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        logger.info("Visualización guardada en: %s", guardar)

    return fig


# ---------------------------------------------------------------------------
# Visualización de métricas
# ---------------------------------------------------------------------------
def visualizar_metricas(
    metricas: MetricasEnjambre,
    titulo: str = "Métricas del Enjambre — QSPP",
    guardar: Optional[str] = None,
    figsize: Tuple[int, int] = (16, 10),
) -> plt.Figure:
    """Genera un dashboard de métricas con 4 subplots.

    Parameters
    ----------
    metricas : MetricasEnjambre
        Métricas calculadas del enjambre.
    titulo : str
        Título del dashboard.
    guardar : str, optional
        Ruta para guardar la imagen.
    figsize : Tuple[int, int]
        Tamaño de la figura.

    Returns
    -------
    plt.Figure
        Figura de matplotlib.
    """
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    fig.suptitle(titulo, fontsize=16, fontweight="bold", y=0.98)

    individuales = metricas.metricas_individuales

    # ── 1. Distribución de distancias ──────────────────────────────
    ax1 = axes[0, 0]
    distancias = [m.distancia_total for m in individuales]
    colores_hist = ["#58a6ff" if m.metodo == "astar" else "#bc8cff"
                    for m in individuales]
    ax1.hist(distancias, bins=20, color="#58a6ff", alpha=0.7, edgecolor="#30363d")
    ax1.axvline(np.mean(distancias), color="#f0883e", linestyle="--",
                linewidth=2, label=f"Media: {np.mean(distancias):.1f}")
    ax1.set_title("Distribución de Distancias", fontsize=12)
    ax1.set_xlabel("Distancia total")
    ax1.set_ylabel("Frecuencia")
    ax1.legend(fontsize=9)

    # ── 2. Eficiencia por robot ────────────────────────────────────
    ax2 = axes[0, 1]
    eficiencias = [m.ratio_eficiencia for m in individuales]
    colores_ef = ["#3fb950" if e > 0.7 else "#f0883e" if e > 0.4 else "#f85149"
                  for e in eficiencias]
    ax2.bar(range(len(eficiencias)), eficiencias, color=colores_ef, alpha=0.8)
    ax2.axhline(y=np.mean(eficiencias), color="#58a6ff", linestyle="--",
                label=f"Media: {np.mean(eficiencias):.2f}")
    ax2.set_title("Ratio de Eficiencia por Robot", fontsize=12)
    ax2.set_xlabel("Robot #")
    ax2.set_ylabel("Eficiencia (directa/total)")
    ax2.set_ylim(0, 1.1)
    ax2.legend(fontsize=9)

    # ── 3. Energía consumida vs. restante ──────────────────────────
    ax3 = axes[1, 0]
    energia_cons = [m.energia_consumida for m in individuales]
    energia_rest = [m.energia_restante for m in individuales]
    x = range(len(individuales))
    ax3.bar(x, energia_cons, color="#f0883e", alpha=0.8, label="Consumida")
    ax3.bar(x, energia_rest, bottom=energia_cons, color="#3fb950",
            alpha=0.6, label="Restante")
    ax3.set_title("Balance Energético por Robot", fontsize=12)
    ax3.set_xlabel("Robot #")
    ax3.set_ylabel("Energía")
    ax3.legend(fontsize=9)

    # ── 4. Método de planificación (pie chart) ─────────────────────
    ax4 = axes[1, 1]
    metodo_counts = {}
    for m in individuales:
        metodo_counts[m.metodo] = metodo_counts.get(m.metodo, 0) + 1

    colores_pie = {
        "quantum": "#bc8cff",
        "astar": "#58a6ff",
        "directo": "#8b949e",
        "desconocido": "#484f58",
    }
    labels = list(metodo_counts.keys())
    sizes = list(metodo_counts.values())
    colors = [colores_pie.get(l, "#58a6ff") for l in labels]

    wedges, texts, autotexts = ax4.pie(
        sizes, labels=[l.upper() for l in labels],
        autopct="%1.0f%%", colors=colors,
        textprops={"color": "#c9d1d9", "fontsize": 10},
        wedgeprops={"edgecolor": "#30363d"},
        startangle=90,
    )
    for autotext in autotexts:
        autotext.set_color("#0d1117")
        autotext.set_fontweight("bold")
    ax4.set_title("Distribución de Métodos", fontsize=12)

    plt.tight_layout(rect=[0, 0, 1, 0.96])

    if guardar:
        fig.savefig(guardar, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        logger.info("Dashboard de métricas guardado en: %s", guardar)

    return fig


# ---------------------------------------------------------------------------
# Visualización de convergencia QAOA
# ---------------------------------------------------------------------------
def visualizar_convergencia(
    historial_coste: List[float],
    titulo: str = "Convergencia QAOA — QSPP",
    guardar: Optional[str] = None,
) -> plt.Figure:
    """Grafica la convergencia del optimizador COBYLA.

    Parameters
    ----------
    historial_coste : List[float]
        Valores de la función de coste por iteración.
    titulo : str
        Título del gráfico.
    guardar : str, optional
        Ruta para guardar.

    Returns
    -------
    plt.Figure
        Figura de matplotlib.
    """
    fig, ax = plt.subplots(figsize=(10, 5))
    n = len(historial_coste)

    ax.plot(range(n), historial_coste, color="#58a6ff", linewidth=1.5,
            alpha=0.8, label="Coste")

    # Media móvil
    if n > 10:
        ventana = min(20, n // 5)
        media_movil = np.convolve(
            historial_coste, np.ones(ventana) / ventana, mode="valid"
        )
        ax.plot(range(ventana - 1, n), media_movil, color="#f0883e",
                linewidth=2, label=f"Media móvil ({ventana})")

    ax.set_title(titulo, fontsize=14, fontweight="bold")
    ax.set_xlabel("Evaluación")
    ax.set_ylabel("Valor de coste")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Anotar mínimo
    if historial_coste:
        idx_min = int(np.argmin(historial_coste))
        val_min = historial_coste[idx_min]
        ax.annotate(
            f"Min: {val_min:.3f}\n(iter {idx_min})",
            xy=(idx_min, val_min),
            xytext=(idx_min + n * 0.1, val_min + (max(historial_coste) - val_min) * 0.3),
            fontsize=9, color="#3fb950",
            arrowprops=dict(arrowstyle="->", color="#3fb950"),
        )

    plt.tight_layout()

    if guardar:
        fig.savefig(guardar, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())

    return fig


# ---------------------------------------------------------------------------
# Animación simple de ejecución de rutas
# ---------------------------------------------------------------------------
def visualizar_energia_enjambre(
    robots: List[Robot],
    titulo: str = "Mapa de Energía del Enjambre",
    area: Tuple[float, float] = (100.0, 100.0),
    guardar: Optional[str] = None,
) -> plt.Figure:
    """Visualiza el nivel de energía de los robots como mapa de calor.

    Parameters
    ----------
    robots : List[Robot]
        Lista de robots con energía actual.
    titulo : str
        Título.
    area : tuple
        Dimensiones del plano.
    guardar : str, optional
        Ruta para guardar.

    Returns
    -------
    plt.Figure
        Figura de matplotlib.
    """
    fig, ax = plt.subplots(figsize=(12, 8))

    xs = [r.posicion[0] for r in robots]
    ys = [r.posicion[1] for r in robots]
    energias = [r.energia for r in robots]

    scatter = ax.scatter(
        xs, ys, c=energias, cmap="RdYlGn", s=50,
        edgecolors="white", linewidths=0.5,
        vmin=0, vmax=100, zorder=3,
    )

    cbar = plt.colorbar(scatter, ax=ax, label="Energía (%)")
    cbar.ax.yaxis.label.set_color("#c9d1d9")
    cbar.ax.tick_params(colors="#8b949e")

    ax.set_xlim(-2, area[0] + 2)
    ax.set_ylim(-2, area[1] + 2)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.set_title(titulo, fontsize=14, fontweight="bold")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")

    plt.tight_layout()

    if guardar:
        fig.savefig(guardar, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())

    return fig
