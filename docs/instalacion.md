# Guía de Instalación — QSPP

## Requisitos del Sistema

| Componente | Versión mínima |
|-----------|---------------|
| Python    | 3.10+         |
| pip       | 23.0+         |
| RAM       | 8 GB (16 GB para >100 robots) |

## Instalación Rápida

### 1. Clonar el repositorio

```bash
git clone https://github.com/diegomartinezcruz/quantum-swarm-path-planner.git
cd quantum-swarm-path-planner
```

### 2. Crear entorno virtual

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux/macOS
source .venv/bin/activate
```

### 3. Instalar dependencias

**Instalación básica (solo A*):**
```bash
pip install -e .
```

**Instalación completa (con Qiskit para QAOA):**
```bash
pip install -e ".[dev]"
pip install qiskit qiskit-aer qiskit-algorithms
```

**Instalación con documentación:**
```bash
pip install -e ".[dev,docs]"
```

### 4. Verificar instalación

```bash
python -c "from qspp import QuantumSwarmPathPlanner; print('✓ QSPP instalado')"
```

Para verificar Qiskit:
```bash
python -c "from qiskit import QuantumCircuit; print('✓ Qiskit disponible')"
```

## Instalación de Desarrollo

```bash
pip install -e ".[dev]"
```

Esto incluye:
- `pytest` para testing
- `black` para formateo
- `ruff` para linting
- `mypy` para typing

## Ejecución de Tests

```bash
# Tests rápidos
pytest

# Tests completos (incluye quantum si Qiskit está instalado)
pytest -v --tb=long

# Solo tests de robot y A*
pytest tests/test_robot.py tests/test_astar.py

# Con cobertura
pytest --cov=qspp --cov-report=html
```

## Ejecución de Ejemplos

```bash
# Ejemplo 1: Inicio rápido (50 robots, A*)
python examples/ejemplo_01_inicio_rapido.py

# Ejemplo 2: Optimización cuántica QAOA
python examples/ejemplo_02_quantum_qaoa.py

# Ejemplo 3: Escalabilidad (200 robots)
python examples/ejemplo_03_escalabilidad.py

# Ejemplo 4: Comparación quantum vs. clásico
python examples/ejemplo_04_comparacion.py
```

## Solución de Problemas

### Qiskit no se instala
```bash
pip install --upgrade pip setuptools wheel
pip install qiskit qiskit-aer
```

### Error de memoria con muchos robots
Reduce `max_robots_quantum` a 4 o usa solo A*:
```python
planner.planificar_rutas(robots, obs, usar_quantum=False)
```

### matplotlib no muestra gráficas
```bash
pip install pyqt5  # o tkinter
```
