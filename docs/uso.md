# Guía de Uso — QSPP

## Uso Básico

### Planificación rápida con A*

```python
from qspp import QuantumSwarmPathPlanner, visualizar
from qspp.core.robot import crear_enjambre, crear_obstaculos_aleatorios

# 1. Crear enjambre y obstáculos
robots = crear_enjambre(50, area=(100.0, 100.0), seed=42)
obstaculos = crear_obstaculos_aleatorios(15, seed=42)

# 2. Planificar
planner = QuantumSwarmPathPlanner(num_robots=50)
resultado = planner.planificar_rutas(robots, obstaculos)

# 3. Visualizar
visualizar(robots, resultado.rutas, obstaculos)
```

### Planificación híbrida (QAOA + A*)

```python
planner = QuantumSwarmPathPlanner(
    num_robots=50,
    n_capas_qaoa=6,           # Profundidad del circuito QAOA
    max_iter_cobyla=100,       # Iteraciones del optimizador
    n_shots=2048,              # Mediciones por evaluación
    max_robots_quantum=8,      # Robots por lote cuántico
)

resultado = planner.planificar_rutas(
    robots, obstaculos,
    usar_quantum=True,         # Habilitar QAOA
)

print(resultado.resumen())
```

## Crear Robots Personalizados

```python
from qspp.core.robot import Robot

robot = Robot(
    robot_id="R-CUSTOM-01",
    posicion=(10.0, 20.0),
    destino=(85.0, 75.0),
    energia=95.0,
    velocidad_max=2.5,
    peso_carga=5.0,
)

print(robot)
print(f"Distancia al destino: {robot.distancia_a_destino:.2f}")
print(f"Puede operar: {robot.puede_operar}")
```

## Crear Obstáculos Personalizados

```python
from qspp.core.robot import Obstaculo

muro = Obstaculo(x_min=40.0, y_min=0.0, x_max=42.0, y_max=80.0)
edificio = Obstaculo(x_min=70.0, y_min=60.0, x_max=85.0, y_max=75.0)

obstaculos = [muro, edificio]
```

## Métricas Detalladas

```python
from qspp.analysis.metrics import CalculadorMetricas

calc = CalculadorMetricas(obstaculos=obstaculos)

# Métricas individuales
metricas_robot = calc.calcular_metricas_robot(
    robot, ruta, metodo="astar"
)
print(f"Eficiencia: {metricas_robot.ratio_eficiencia:.2%}")
print(f"Energía consumida: {metricas_robot.energia_consumida:.1f}")

# Métricas del enjambre completo
metricas_enjambre = calc.calcular_metricas_enjambre(
    robots, resultado.rutas, resultado.metodo_usado,
    tiempo_planificacion=resultado.tiempo_total,
)
print(metricas_enjambre.tabla_resumen())
```

## Visualizaciones Disponibles

### Mapa de rutas
```python
from qspp.analysis.visualization import visualizar

fig = visualizar(
    robots, resultado.rutas, obstaculos,
    metodos=resultado.metodo_usado,
    titulo="Mi planificación",
    guardar="mi_mapa.png",
)
```

### Dashboard de métricas
```python
from qspp.analysis.visualization import visualizar_metricas

fig = visualizar_metricas(
    metricas_enjambre,
    guardar="dashboard.png",
)
```

### Convergencia QAOA
```python
from qspp.analysis.visualization import visualizar_convergencia

fig = visualizar_convergencia(
    resultado.resultado_quantum.historial_coste,
    guardar="convergencia.png",
)
```

### Mapa de energía
```python
from qspp.analysis.visualization import visualizar_energia_enjambre

fig = visualizar_energia_enjambre(robots, guardar="energia.png")
```

## Configuración Avanzada

### Parámetros del planificador

| Parámetro | Default | Descripción |
|-----------|---------|-------------|
| `num_robots` | 50 | Robots máximos |
| `area` | (100, 100) | Dimensiones del plano |
| `n_capas_qaoa` | 6 | Capas del circuito QAOA (5-10) |
| `n_shots` | 2048 | Mediciones por evaluación |
| `max_iter_cobyla` | 150 | Iteraciones máx. de COBYLA |
| `max_robots_quantum` | 8 | Robots por lote cuántico |
| `resolucion_grid` | 2.0 | Tamaño de celda A* |
| `seed` | 42 | Semilla global |

### Tips de rendimiento

- **50 robots**: `resolucion_grid=2.0` (rápido)
- **100 robots**: `resolucion_grid=2.5` (equilibrado)
- **200 robots**: `resolucion_grid=3.0`, solo A* (escalable)
- **QAOA**: `max_robots_quantum=4-8`, `n_shots=512-2048`
