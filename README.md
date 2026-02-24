<p align="center">
  <h1 align="center">⚛️ Quantum Swarm Path Planner (QSPP)</h1>
  <p align="center">
    <strong>Optimización cuántica de rutas para enjambres de 50-200 robots simultáneos</strong>
  </p>
  <p align="center">
    <em>Framework híbrido QAOA + A* con Qiskit</em>
  </p>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.10+-blue?style=flat-square&logo=python" alt="Python">
  <img src="https://img.shields.io/badge/qiskit-1.0+-blueviolet?style=flat-square&logo=ibm" alt="Qiskit">
  <img src="https://img.shields.io/badge/license-MIT-green?style=flat-square" alt="License">
  <img src="https://img.shields.io/badge/robots-50--200-orange?style=flat-square" alt="Robots">
  <img src="https://img.shields.io/badge/status-beta-yellow?style=flat-square" alt="Status">
</p>

---

## 📋 Descripción

**Quantum Swarm Path Planner (QSPP)** es un framework de planificación de rutas
para enjambres robóticos que combina **optimización cuántica (QAOA)** con 
**algoritmos clásicos (A*)** para encontrar rutas óptimas evitando obstáculos y
colisiones entre robots.

### ¿Por qué computación cuántica para path planning?

La planificación de rutas para enjambres es un problema de optimización combinatoria
NP-hard.  A medida que el número de robots crece, el espacio de soluciones explota
exponencialmente.  QAOA (Quantum Approximate Optimization Algorithm) explora este
espacio de forma más eficiente que los métodos clásicos, aprovechando la superposición
y el entrelazamiento cuántico.

### Características Principales

| Feature | Detalle |
|---------|---------|
| 🤖 **Enjambres grandes** | Soporte para 50-200 robots simultáneos |
| ⚛️ **QAOA cuántico** | 8 qubits/robot, 5-10 capas de profundidad |
| 🧮 **Optimización COBYLA** | Optimización variacional clásica-cuántica |
| 🔧 **Fallback A*** | Planificación clásica si QAOA no converge |
| 📊 **Métricas completas** | Distancia, energía, colisiones, eficiencia |
| 🎨 **Visualización** | Mapas de rutas, dashboards, convergencia |
| 🔋 **Modelo energético** | Consumo según distancia y carga |
| 🧪 **Suite de tests** | 50+ tests con pytest |

---

## 🚀 Inicio Rápido

### Instalación

```bash
# Clonar repositorio
git clone https://github.com/diegomartinezcruz/quantum-swarm-path-planner.git
cd quantum-swarm-path-planner

# Crear entorno virtual
python -m venv .venv
.venv\Scripts\activate  # Windows
# source .venv/bin/activate  # Linux/macOS

# Instalar
pip install -e .

# (Opcional) Instalar Qiskit para optimización cuántica
pip install qiskit qiskit-aer qiskit-algorithms
```

### Ejemplo Funcional

```python
from qspp import QuantumSwarmPathPlanner, visualizar
from qspp.core.robot import crear_enjambre, crear_obstaculos_aleatorios
from qspp.analysis.metrics import CalculadorMetricas

# 1. Crear enjambre de 50 robots y obstáculos
robots = crear_enjambre(50, area=(100.0, 100.0), seed=42)
obstaculos = crear_obstaculos_aleatorios(15, seed=42)

# 2. Planificar rutas (quantum + fallback A*)
planner = QuantumSwarmPathPlanner(num_robots=50)
resultado = planner.planificar_rutas(robots, obstaculos)

# 3. Ver resultados
print(resultado.resumen())
# ════════════════════════════════════════════
#   Robots planificados : 50
#   Tasa de éxito       : 100.0%
#   Distancia total     : 3842.15 u
#   Tiempo total        : 1.234 s
# ════════════════════════════════════════════

# 4. Visualizar
fig = visualizar(robots, resultado.rutas, obstaculos)

# 5. Métricas detalladas
calc = CalculadorMetricas(obstaculos=obstaculos)
metricas = calc.calcular_metricas_enjambre(
    robots, resultado.rutas, resultado.metodo_usado,
)
print(metricas.tabla_resumen())
```

---

## 📁 Estructura del Proyecto

```
Quantum Swarm Path Planner (QSPP)/
├── src/
│   └── qspp/
│       ├── __init__.py              # Exports principales
│       ├── core/
│       │   ├── __init__.py
│       │   ├── robot.py             # Robot, Obstáculo, fábricas
│       │   └── planner.py           # QuantumSwarmPathPlanner
│       ├── quantum/
│       │   ├── __init__.py
│       │   ├── qaoa.py              # Circuito QAOA, Hamiltoniano
│       │   └── optimizer.py         # Optimizador COBYLA + Aer
│       ├── classical/
│       │   ├── __init__.py
│       │   └── astar.py             # Planificador A*
│       └── analysis/
│           ├── __init__.py
│           ├── metrics.py           # Métricas cuantitativas
│           └── visualization.py     # Visualización matplotlib
├── tests/
│   ├── conftest.py                  # Fixtures compartidos
│   ├── test_robot.py                # Tests de Robot y Obstáculo
│   ├── test_astar.py                # Tests de A*
│   ├── test_quantum.py              # Tests de QAOA y optimizador
│   ├── test_planner.py              # Tests de integración
│   └── test_metrics.py              # Tests de métricas
├── examples/
│   ├── ejemplo_01_inicio_rapido.py  # 50 robots con A*
│   ├── ejemplo_02_quantum_qaoa.py   # Optimización cuántica
│   ├── ejemplo_03_escalabilidad.py  # 200 robots
│   └── ejemplo_04_comparacion.py    # Quantum vs. Clásico
├── docs/
│   ├── arquitectura.md              # Diagrama de arquitectura
│   ├── instalacion.md               # Guía de instalación
│   ├── uso.md                       # Guía de uso
│   └── api_reference.md             # Referencia de API
├── pyproject.toml                   # Configuración del proyecto
├── LICENSE                          # MIT License
├── .gitignore
└── README.md                        # Este archivo
```

---

## ⚛️ Arquitectura Cuántica

### Flujo Híbrido

```
Robot(pos, dest, energía)
        │
        ▼
┌──────────────────┐
│  Hamiltoniano    │  H = H_distancia + H_colisión + H_energía
│  QUBO            │
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  Circuito QAOA   │  8 qubits/robot × 5-10 capas
│  (Qiskit)        │  U(γ,β) = [U_B(β_p)·U_C(γ_p)]^p |+⟩
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  COBYLA          │  Optimiza γ, β → min ⟨ψ|H|ψ⟩
│  (scipy)         │  2048 shots/evaluación
└────────┬─────────┘
         │
    ┌────┴────┐
    │         │
    ▼         ▼
 ✓ Ruta    ✗ Fallback
 Quantum      A*
```

### Codificación

- **8 qubits por robot** → 256 posibles waypoints intermedios
- **Hamiltoniano QUBO** con términos Z (individuales) y ZZ (interacciones)
- **COBYLA** como optimizador por su robustez con ruido cuántico
- **Simulador Aer** para ejecución local

---

## 📊 Métricas

QSPP calcula 7 métricas clave:

| Métrica | Descripción | Fórmula |
|---------|-------------|---------|
| **Distancia total** | Longitud de la ruta | Σ ‖p_{i+1} - p_i‖ |
| **Eficiencia** | Calidad de la ruta | dist_directa / dist_total |
| **Energía consumida** | Gasto energético | dist × 0.5 × (1 + 0.01 × carga) |
| **Colisiones obs.** | Cruces con obstáculos | Σ intersecciones |
| **Colisiones robots** | Proximidad entre robots | pares con dist < umbral |
| **Suavidad** | Cambios de dirección | Σ |Δθ| |
| **Tiempo** | Duración de planificación | t_quantum + t_clasico |

---

## 🧪 Testing

```bash
# Ejecutar todos los tests
pytest

# Tests rápidos (sin quantum)
pytest -m "not slow and not quantum"

# Con cobertura
pytest --cov=qspp --cov-report=term-missing

# Tests específicos
pytest tests/test_robot.py -v
pytest tests/test_planner.py::TestPlanificadorClasico -v
```

---

## 📖 Ejemplos

| # | Ejemplo | Descripción | Robots |
|---|---------|-------------|--------|
| 1 | [Inicio Rápido](examples/ejemplo_01_inicio_rapido.py) | Planificación A* básica | 50 |
| 2 | [Quantum QAOA](examples/ejemplo_02_quantum_qaoa.py) | Circuito QAOA completo | 8 |
| 3 | [Escalabilidad](examples/ejemplo_03_escalabilidad.py) | Test de 50-200 robots | 200 |
| 4 | [Comparación](examples/ejemplo_04_comparacion.py) | Quantum vs. Clásico | 10-40 |

```bash
# Ejecutar cualquier ejemplo
python examples/ejemplo_01_inicio_rapido.py
```

---

## 🔧 Tecnologías

| Tecnología | Versión | Uso |
|-----------|---------|-----|
| [Qiskit](https://qiskit.org/) | ≥1.0 | Circuitos cuánticos |
| [Qiskit Aer](https://github.com/Qiskit/qiskit-aer) | ≥0.13 | Simulación cuántica |
| [NumPy](https://numpy.org/) | ≥1.24 | Cálculo numérico |
| [SciPy](https://scipy.org/) | ≥1.11 | Optimización COBYLA |
| [Matplotlib](https://matplotlib.org/) | ≥3.7 | Visualización |
| [NetworkX](https://networkx.org/) | ≥3.1 | Grafos auxiliares |
| [pytest](https://pytest.org/) | ≥7.4 | Testing |

---

## 📄 Licencia

Este proyecto está licenciado bajo la **MIT License** — ver [LICENSE](LICENSE).

---

## 👤 Autor

**Diego Eduardo Martinez Cruz**

- GitHub: [@diegomartinezcruz](https://github.com/diegomartinezcruz)
- Proyecto: [Quantum Swarm Path Planner](https://github.com/diegomartinezcruz/quantum-swarm-path-planner)

---

## 🤝 Contribuciones

Las contribuciones son bienvenidas. Por favor:

1. Haz fork del repositorio
2. Crea una rama (`git checkout -b feature/mi-feature`)
3. Commit tus cambios (`git commit -m 'feat: agregar mi feature'`)
4. Push a la rama (`git push origin feature/mi-feature`)
5. Abre un Pull Request

---

<p align="center">
  <sub>Hecho con ❤️ y qubits por Diego Eduardo Martinez Cruz — 2026</sub>
</p>
