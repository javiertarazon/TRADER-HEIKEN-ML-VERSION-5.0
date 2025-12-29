<!-- 🤖 Guía para agentes AI en Bot Trader Copilot v4.11 -->
# 🚀 Instrucciones para GitHub Copilot - Bot Trader Copilot v4.11

## 📋 Resumen Ejecutivo

**copilot-bot-v-4.11**: Sistema modular de trading que combina **estrategias técnicas + ML + soporte live MT5/CCXT**.

### Punto de entrada único
```powershell
python descarga_datos/main.py --backtest  # Backtesting + optimización
python descarga_datos/main.py --optimize  # Optuna parameter tuning → models/
python descarga_datos/main.py --live      # Sandbox CCXT
python descarga_datos/main.py --live-mt5  # Live MetaTrader 5
```

### Datos y configuración
- **Configuración centralizada**: `descarga_datos/config/config.yaml` (símbolos, timeframes, riesgos)
- **Flujo de datos**: SQLite (primario) → CSV fallback → auto-descarga en `utils/storage.py`
- **Resultados**: Backtest results → `data/dashboard_results/`, modelos → `models/`
- **Documentación clave**: Ver `ACCION_INMEDIATA.txt` y `descarga_datos/ARCHIVOS MD/00_INDICE_MAESTRO.md`

## 🏗️ Arquitectura y flujos principales

### Componentes clave
| Componente | Ubicación | Responsabilidad |
|---|---|---|
| **Estrategia** | `strategies/ultra_detailed_heikin_ashi_ml_strategy.py` | Señales de trading + ML |
| **Indicadores** | `indicators/technical_indicators.py` | TALIB wrappers, Heikin Ashi |
| **Data providers** | `core/{ccxt_live_data,mt5_live_data}.py` | CCXT (Binance) y MT5 (Deriv) |
| **Ejecutores** | `core/{ccxt,mt5}_order_executor.py` | Colocación de órdenes |
| **Orquestación** | `core/orchestrator_alert_integration.py` | Ciclo 5s: datos→señales→órdenes |
| **Riesgos** | `core/risk_manager.py` | ATR stops, posición máx, drawdown |
| **Helpers** | `utils/` (storage, logger, validators, talib_wrapper) | Reutilizables en todos lados |

### Flujo crítico (cada 5 segundos en live)
```
1. Obtener barras OHLCV (últimas 200 barras 15m)
2. Calcular indicadores: Heikin Ashi, RSI, MACD, Bollinger
3. Generar señales: ML + análisis técnico
4. Validar riesgo: ATR stops, máx posiciones
5. Ejecutar orden (si señal)
6. Actualizar posiciones y P&L
7. Dashboard actualiza (Streamlit)
```


### Flujo de trabajo crítico y comandos básicos (PowerShell)
1. Instalar dependencias (una sola vez):
   ```powershell
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. Backtest completo:
   ```powershell
   python descarga_datos/main.py --backtest
   ```
3. Optimización con Optuna (almacena modelos en `models/`):
   ```powershell
   python descarga_datos/main.py --optimize
   ```
4. Live trading en sandbox o MT5:
   ```powershell
   python descarga_datos/main.py --live          # sandbox CCXT
   python descarga_datos/main.py --live-mt5      # MetaTrader 5
   ```
5. Diagnósticos rápidos (MT5 y AutoTrading):
   - `python descarga_datos/tests/diagnose_simple.py`
   - `python descarga_datos/tests/enable_autotrading.py`
   - `python descarga_datos/tests/wait_for_autotrading.py`

## 🎯 Convenciones y reglas de oro

### Lectura obligatoria antes de cualquier cambio
1. `ACCION_INMEDIATA.txt` - Estado actual y problemas críticos
2. `README.md` - Descripción general del sistema
3. `descarga_datos/ARCHIVOS MD/00_INDICE_MAESTRO.md` - Mapa de documentación

Usa los índices para validar que has revisado todas las secciones relevantes antes de proponer cambios.

### Bloques protegidos
- **Archivos Core**: No modificar estructura de `strategies/ultra_detailed_heikin_ashi_ml_strategy.py`, `main.py`, o módulos core sin justificación expresa
- **Documentación**: No crear `.md` o `.txt` nuevos sin solicitud explícita del usuario
- **Datos**:  Usar SOLO datos reales descargados/live, nunca datos sintéticos o artificiales

### Políticas de almacenamiento (CUMPLIMIENTO ESTRICTO)
| Tipo | Ubicación | Regla |
|---|---|---|
| Documentación | `descarga_datos/ARCHIVOS MD/` | ❌ Nunca en raíz; catalogar en índices |
| Tests | `descarga_datos/tests/` | `test_*.py`, `check_*.py`, `validation_*.py` |
| Utilidades | `descarga_datos/utils/` | Reutilizables antes de duplicar |
| Datos | `descarga_datos/data/` | CSV, JSON, DB, resultados backtests |
| Logs | `descarga_datos/logs/` | Solo archivos `.log` |
| Código core | `descarga_datos/{core,strategies,indicators}/` | Movimiento minimizado |

## 🔗 Integraciones críticas

### Data providers (Exchanges + Brokers)
- **CCXT** (Binance/Bybit): En `core/ccxt_live_data.py`, credenciales en `.env`
- **MT5** (Deriv): En `core/mt5_live_data.py`, usa `MT5_LOGIN`, `MT5_PASSWORD` en `.env`
- **Datos**: Siempre verificar en SQLite primero; usar `ensure_data_availability()` si falta

### Componentes interdependientes
- `risk_manager.py` ← usado por ejecutores (MT5, CCXT) y orquestador
- `alert_manager.py` ← genera alertas para dashboard + señales
- `storage.py` ← centraliza lectura/escritura: DB, CSV, caché
- `talib_wrapper.py` ← fallback pandas si TALIB no disponible

### Dashboard y visualización
- **Streamlit**: `descarga_datos/dashboard.py` (puerto fallback: 8519-8523)
- **Datos**: Desde `descarga_datos/data/dashboard_results/` (JSON/CSV)

## 🚨 Prevención de errores críticos

### Serialización JSON (NUNCA datetime directo)
```python
# ❌ MAL: Causa errores cada 5 minutos
position['open_time'] = datetime.now()  # Objeto no serializable
json.dump(position_history, file)

# ✅ BIEN: Usar siempre convert_to_json_serializable()
position['open_time'] = datetime.now().isoformat()
from utils.storage import convert_to_json_serializable
json.dump(convert_to_json_serializable(data), file)
```

### Validación de entrada numérica
```python
# ✅ REQUERIDO: Normaliza valores antes de cálculos sensibles
from utils.validators import validate_numeric_input
stop_loss = validate_numeric_input(atr_value, default=50.0)
```

### Shutdown graceful (obligatorio en orchestrators)
```python
# ✅ PATRÓN CORRECTO: try/except/finally
async def shutdown(self):
    try:
        await self.connection.close()
    except asyncio.CancelledError:
        pass
    finally:
        self.resources = None  # Libera memoria
```

### Métodos requeridos en clases
- ✅ Implementar TODOS los métodos abstractos en `risk_manager.py`: `calculate_position_risk`, `validate_position`, `update_stops`
- ✅ Verificar métodos antes de commits usando `hasattr()`
- ❌ NUNCA dejar métodos sin implementar

## 📋 Reglas de integridad de datos

- **Solo datos reales**: Todas las operaciones deben usar datos reales descargados o live. ❌ Nunca datos sintéticos o artificiales
- **Verificación de datos**: Siempre comprobar SQLite primero → CSV fallback → auto-descarga
- **Normalización de métricas**: Win rate debe ser decimal (0-1), no porcentaje
- **Gestión de riesgos**: ATR-based stops, límites de drawdown desde config

## 📋 Respuestas y comunicación

- **Idioma obligatorio**: Español para todas las respuestas y cambios
- **Lectura previa**: Mencionar archivos `.md` y `.txt` consultados antes de proponer cambios
- **No crear documentación**: Sin solicitud explícita, no crear `.md` o `.txt` nuevos
- **Verificar cambios**: Probar comandos si el cambio los afecta directamente

## 📁 Política de almacenamiento de archivos (OBLIGATORIO)

🚨 **CUMPLIMIENTO ESTRICTO**: Todos los archivos DEBEN guardarse en sus carpetas designadas.

### Regla Única: Usa Rutas Relativas Desde el Script
```python
# ✅ SIEMPRE CORRECTO
from pathlib import Path
doc_path = Path(__file__).parent.parent / "ARCHIVOS MD" / "my_doc.md"
test_path = Path(__file__).parent.parent / "tests" / "test_feature.py"
data_path = Path(__file__).parent.parent / "data" / "results.csv"

# ❌ NUNCA HAGAS ESTO
Path(".") / "data.csv"  # Duplica carpetas
Path("data") / "file"   # Ruta absoluta implícita
```

### Verificación Antes de Guardar
```
[ ] ¿Es .md o .txt?        → descarga_datos/ARCHIVOS MD/
[ ] ¿Es test_*.py?         → descarga_datos/tests/
[ ] ¿Es utilidad?          → descarga_datos/utils/
[ ] ¿Es datos/resultados?  → descarga_datos/data/
[ ] ¿Es archivo .log?      → descarga_datos/logs/
[ ] ¿Es en raíz?           → SOLO si main.py o requirements.txt
```

## ⚠️ Estructura de directorios prohibida

**NUNCA crear estas estructuras** (causan corrupción de datos):
```
❌ descarga_datos/descarga_datos/data/  ← DUPLICADO
❌ data/ (en raíz)                     ← DUPLICADO  
❌ logs/ (en raíz)                     ← DUPLICADO
❌ descarga_datos/data/descarga_datos/ ← DUPLICADO ANIDADO
```

Si se detectan: (1) PARAR operaciones, (2) Mover datos a `descarga_datos/data/`, (3) Eliminar duplicados, (4) Corregir rutas en código.


## 🔍 Matriz de errores comunes

| Problema | Solución |
|---|---|
| `datetime` en JSON | Usar `.isoformat()` y `convert_to_json_serializable()` |
| Métodos faltantes | Implementar TODOS los métodos abstractos antes de commit |
| Conexiones sin cerrar | try/except/finally + await close() |
| Tipos inconsistentes | Validar con `validate_numeric_input()` |
| Rutas absolutas | SIEMPRE `Path(__file__).parent.parent / "..."` |
| Datos sintéticos | SOLO datos reales descargados o live |
| Archivos en raíz | Guardar en carpetas designadas, NUNCA en raíz |

---

**Última actualización**: 26 de diciembre de 2025  
**Versión**: 4.11  
**Estado**: ✅ LIVE MT5 OPERATIVO 24/7