# Referencia de API — QSPP

## `qspp.core.robot`

### `Robot`

```python
@dataclass
class Robot:
    robot_id: str            # Identificador único
    posicion: Posicion       # (x, y) actual
    destino: Posicion        # (x, y) objetivo
    energia: float           # [0.0, 100.0]
    velocidad_max: float     # unidades/paso
    peso_carga: float        # afecta consumo
    status: RobotStatus      # IDLE, EN_RUTA, LLEGADO, ERROR, SIN_ENERGIA
```

**Propiedades:**
- `distancia_a_destino: float` — Distancia euclidiana al destino
- `puede_operar: bool` — True si energía > 5% y status ≠ ERROR
- `progreso: float` — Porcentaje de ruta completada

**Métodos:**
- `consumir_energia(distancia) → float` — Aplica consumo energético
- `mover_a(posicion)` — Mueve al robot (limitado por velocidad)
- `asignar_ruta(ruta)` — Asigna ruta planificada
- `ejecutar_paso() → bool` — Ejecuta un waypoint de la ruta
- `reset()` — Reinicia a estado IDLE

### `Obstaculo`

```python
@dataclass(frozen=True)
class Obstaculo:
    x_min: float
    y_min: float
    x_max: float
    y_max: float
```

**Métodos:**
- `contiene_punto(punto) → bool`
- `intersecta_segmento(p1, p2) → bool`

### Fábricas

- `crear_enjambre(n, area, energia_rango, seed) → List[Robot]`
- `crear_obstaculos_aleatorios(n, area, tamano_max, seed) → List[Obstaculo]`

---

## `qspp.core.planner`

### `QuantumSwarmPathPlanner`

```python
planner = QuantumSwarmPathPlanner(
    num_robots=50,
    area=(100.0, 100.0),
    n_capas_qaoa=6,
    n_shots=2048,
    max_iter_cobyla=150,
    max_robots_quantum=8,
    resolucion_grid=2.0,
    seed=42,
)
```

**Métodos:**
- `planificar_rutas(robots, obstaculos, usar_quantum, verbose) → ResultadoPlanificacion`

### `ResultadoPlanificacion`

| Campo | Tipo | Descripción |
|-------|------|-------------|
| `rutas` | `Dict[str, List[Posicion]]` | Rutas por robot_id |
| `metodo_usado` | `Dict[str, str]` | "quantum", "astar", "directo" |
| `distancias` | `Dict[str, float]` | Distancia por robot |
| `tiempo_total` | `float` | Tiempo de planificación |
| `tasa_exito` | `float` | Porcentaje de rutas válidas |

---

## `qspp.quantum.qaoa`

### `CircuitoQAOA`

```python
circuito = CircuitoQAOA(
    n_robots=8,
    n_capas=6,
    coeficientes={"Z_0": 1.0, "ZZ_0_8": 2.0},
)
qc = circuito.construir()  # → QuantumCircuit
```

### `construir_hamiltoniano_coste`

```python
coeficientes = construir_hamiltoniano_coste(
    n_robots=8,
    distancias=np.array(...),  # (n_robots, 8)
    penalizacion_colision=10.0,
    penalizacion_energia=5.0,
    energias=np.array([...]),
)
```

---

## `qspp.quantum.optimizer`

### `OptimizadorQAOA`

```python
opt = OptimizadorQAOA(
    circuito_qaoa=circuito,
    n_shots=2048,
    max_iter=200,
    tol=1e-4,
    seed_simulador=42,
)
resultado = opt.optimizar(seed=42)  # → ResultadoOptimizacion
```

---

## `qspp.classical.astar`

### `PlanificadorAStar`

```python
astar = PlanificadorAStar(
    area=(100.0, 100.0),
    resolucion=2.0,
    margen_seguridad=1.5,
)
resultado = astar.buscar_ruta(robot, obstaculos)  # → ResultadoAStar
resultados = astar.buscar_rutas_enjambre(robots, obstaculos)  # → Dict
```

---

## `qspp.analysis.metrics`

### `CalculadorMetricas`

```python
calc = CalculadorMetricas(obstaculos, umbral_colision_robots=3.0)
m_robot = calc.calcular_metricas_robot(robot, ruta, metodo)
m_enjambre = calc.calcular_metricas_enjambre(robots, rutas, metodos, tiempo)
```

---

## `qspp.analysis.visualization`

| Función | Descripción |
|---------|-------------|
| `visualizar(...)` | Mapa de rutas del enjambre |
| `visualizar_metricas(...)` | Dashboard de 4 gráficas |
| `visualizar_convergencia(...)` | Convergencia QAOA |
| `visualizar_energia_enjambre(...)` | Mapa de calor de energía |
