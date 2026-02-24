# Arquitectura — Quantum Swarm Path Planner

## Visión General

QSPP implementa una arquitectura **híbrida cuántico-clásica** diseñada para escalar
de 50 a 200+ robots simultáneamente.

## Diagrama de Componentes

```
┌──────────────────────────────────────────────────────────────────┐
│                    QuantumSwarmPathPlanner                        │
│                      (Orquestador)                               │
├─────────────────┬──────────────────────┬─────────────────────────┤
│                 │                      │                         │
│   ┌─────────────▼──────┐  ┌───────────▼──────────┐              │
│   │   Fase Cuántica    │  │   Fase Clásica       │              │
│   │                    │  │                      │              │
│   │  ┌──────────────┐  │  │  ┌───────────────┐  │              │
│   │  │ Hamiltoniano │  │  │  │ A* Pathfinder │  │              │
│   │  │    QUBO      │  │  │  │               │  │              │
│   │  └──────┬───────┘  │  │  │ • Grid 2D     │  │              │
│   │         │          │  │  │ • 8 direcciones│  │              │
│   │  ┌──────▼───────┐  │  │  │ • Suavizado   │  │              │
│   │  │ Circuito     │  │  │  └───────────────┘  │              │
│   │  │ QAOA         │  │  │                      │              │
│   │  │              │  │  └──────────────────────┘              │
│   │  │ • 8 qb/robot │  │                                       │
│   │  │ • 5-10 capas │  │  ┌──────────────────────┐              │
│   │  └──────┬───────┘  │  │   Análisis           │              │
│   │         │          │  │                      │              │
│   │  ┌──────▼───────┐  │  │  • Métricas          │              │
│   │  │ Optimizador  │  │  │  • Visualización     │              │
│   │  │ COBYLA       │  │  │  • Convergencia      │              │
│   │  │              │  │  │  • Dashboard          │              │
│   │  │ • Aer Sim    │  │  └──────────────────────┘              │
│   │  │ • 2048 shots │  │                                       │
│   │  └──────────────┘  │                                       │
│   └────────────────────┘                                       │
└──────────────────────────────────────────────────────────────────┘
```

## Flujo de Planificación

1. **Entrada**: Lista de robots (posición, destino, energía) + obstáculos
2. **Fase Cuántica** (si disponible):
   - Se dividen los robots en lotes de ≤8 (limitación del simulador)
   - Se construye el Hamiltoniano QUBO por lote
   - Se ejecuta QAOA con COBYLA en el simulador Aer
   - Se decodifican los waypoints óptimos
3. **Fase Clásica** (fallback):
   - Los robots sin ruta cuántica válida usan A*
   - Grid discreto con 8 direcciones + suavizado
4. **Post-proceso**: Asignación de rutas, cálculo de métricas

## Codificación Cuántica

Cada robot se codifica con **8 qubits** (2^8 = 256 posibles waypoints):

```
|robot_0⟩ = |q₀q₁q₂q₃q₄q₅q₆q₇⟩
                                    → Índice de waypoint [0, 255]
```

El Hamiltoniano de coste tiene tres componentes:

- **H_distancia**: Penaliza waypoints lejanos al destino
- **H_colisión**: Penaliza coincidencia de waypoints entre robots (ZZ)
- **H_energía**: Penaliza rutas que exceden la energía disponible (Z)

## Módulos

| Módulo | Responsabilidad |
|--------|----------------|
| `core.robot` | Entidades del dominio (Robot, Obstáculo) |
| `core.planner` | Orquestador principal |
| `quantum.qaoa` | Circuito QAOA parametrizado |
| `quantum.optimizer` | Optimización COBYLA + simulación |
| `classical.astar` | Planificador A* |
| `analysis.metrics` | Métricas cuantitativas |
| `analysis.visualization` | Gráficas y dashboards |
