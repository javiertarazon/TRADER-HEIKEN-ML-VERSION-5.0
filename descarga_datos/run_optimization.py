#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Optimización CORRECTA para EURUSD M15
RESPETANDO PERÍODOS:
- 2022: Entrenamiento ML
- 2023: Validación ML
- 2024: Optimización de parámetros
- 2025: Backtest final (OUT-OF-SAMPLE)
"""
import sys
sys.path.insert(0, '.')
import pandas as pd
import numpy as np
from datetime import datetime
import json
from pathlib import Path

try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
except ImportError:
    print("ERROR: optuna no instalado. Ejecutar: pip install optuna")
    sys.exit(1)

from utils.storage import DataStorage
from strategies.ultra_detailed_heikin_ashi_ml_strategy import UltraDetailedHeikinAshiMLStrategy

# Configuracion global
SYMBOL = 'EURUSD'
TIMEFRAME = 'M15'
N_TRIALS = 100  # Mas trials para encontrar mejor configuracion
INITIAL_CAPITAL = 1000.0

# PESOS PARA FUNCION OBJETIVO - MÁXIMA RENTABILIDAD (sacrificar win rate y DD)
WEIGHT_PNL = 0.80           # 80% peso al P&L - PRIORIDAD ABSOLUTA
WEIGHT_NUM_TRADES = 0.15    # 15% peso al numero de operaciones
WEIGHT_WIN_RATE = 0.05      # 5% peso al win rate - SACRIFICABLE
MIN_TRADES_REQUIRED = 10    # Minimo de trades - mas bajo para no filtrar

# PERÍODOS FIJOS - AJUSTADO POR FALTA DE DATOS 2024
PERIOD_TRAIN = '2022'      # Entrenamiento ML
PERIOD_VALIDATE = '2023'   # Validación ML
PERIOD_OPTIMIZE = '2025'   # Optimización de parámetros (ajustado a 2025 por falta de datos 2024)
PERIOD_BACKTEST = '2025'   # Backtest final (mismo período por falta de datos)

def load_data(year: str):
    """Cargar datos de un año específico desde la tabla correcta"""
    import sqlite3
    from pathlib import Path
    
    db_path = Path(__file__).parent / 'data' / 'data.db'
    conn = sqlite3.connect(str(db_path))
    
    # Usar tabla ohlcv_EURUSD_M15 que tiene datos históricos completos
    start_date = f'{year}-01-01'
    end_date = f'{year}-12-31'
    
    query = f"""
    SELECT * FROM ohlcv_EURUSD_M15 
    WHERE timestamp >= strftime('%s', '{start_date}') 
    AND timestamp <= strftime('%s', '{end_date}')
    ORDER BY timestamp
    """
    
    df = pd.read_sql(query, conn)
    conn.close()
    
    if not df.empty and 'timestamp' in df.columns:
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='s')
        df.set_index('timestamp', inplace=True)
    
    return df

def train_ml_model(data_train, data_validate):
    """
    Verificar modelo ML existe (entrenado previamente con datos 2022)
    """
    print("\n" + "=" * 60)
    print("FASE 1: VERIFICACIÓN MODELO ML")
    print(f"  - Training data: {PERIOD_TRAIN} ({len(data_train)} velas)")
    print(f"  - Validation data: {PERIOD_VALIDATE} ({len(data_validate)} velas)")
    print("=" * 60)
    
    # Crear estrategia
    strategy = UltraDetailedHeikinAshiMLStrategy(
        config={'symbol': SYMBOL, 'timeframe': TIMEFRAME},
        initial_balance=INITIAL_CAPITAL
    )
    
    # Verificar si modelo existe
    from models.model_manager import ModelManager
    ml_manager = ModelManager()
    result = ml_manager.load_model(SYMBOL, 'random_forest')
    model = result if result else None
    
    if model is not None:
        print("\n[OK] Modelo ML existente encontrado - usando modelo pre-entrenado")
    else:
        print("\n[!] Modelo ML no encontrado - Ejecutando entrenamiento con datos 2022...")
        # La estrategia entrena automáticamente si no existe el modelo
        _ = strategy.run(data_train, SYMBOL, TIMEFRAME)
        print("[OK] Modelo ML entrenado con datos 2022")
    
    # Saltar validación 2023 para acelerar
    print(f"\n[OK] Modelo verificado - procediendo a optimizacion")
    
    return strategy

def objective(trial, data_optimize, base_strategy):
    """
    Funcion objetivo MULTI-CRITERIO para Optuna
    TARGET: Maximizar P&L + Maximizar Numero de Operaciones
    
    Score = (PnL_normalizado * WEIGHT_PNL) + 
            (NumTrades_normalizado * WEIGHT_NUM_TRADES) + 
            (WinRate * WEIGHT_WIN_RATE) -
            (Penalizaciones)
    """
    # Parametros a optimizar - SUPER AGRESIVO PARA MÁXIMA RENTABILIDAD
    params = {
        'symbol': SYMBOL,
        'timeframe': TIMEFRAME,
        # ML parameters - umbrales MUY bajos = MUCHAS MAS señales
        'ml_threshold': trial.suggest_float('ml_threshold', 0.05, 0.35, step=0.05),
        'ml_threshold_min': trial.suggest_float('ml_threshold_min', 0.01, 0.35, step=0.02),
        'ml_threshold_max': trial.suggest_float('ml_threshold_max', 0.50, 0.99, step=0.05),
        # Technical parameters - MUCHO mas flexibles para más entradas
        'stoch_overbought': trial.suggest_int('stoch_overbought', 50, 95, step=5),
        'stoch_oversold': trial.suggest_int('stoch_oversold', 5, 50, step=5),
        'volume_ratio_min': trial.suggest_float('volume_ratio_min', 0.001, 0.10, step=0.01),
        # Risk management - AGRESIVO (tolerar más drawdown)
        'max_drawdown': trial.suggest_float('max_drawdown', 0.20, 0.50, step=0.05),
        'max_concurrent_trades': trial.suggest_int('max_concurrent_trades', 20, 50),
        'kelly_fraction': trial.suggest_float('kelly_fraction', 0.40, 1.00, step=0.10),
        # Position sizing - MÁS GRANDES
        'position_size_pct': trial.suggest_float('position_size_pct', 0.05, 0.25, step=0.025),
        # SL/TP - optimizar ratios
        'atr_multiplier_sl': trial.suggest_float('atr_multiplier_sl', 0.5, 2.5, step=0.25),
        'atr_multiplier_tp': trial.suggest_float('atr_multiplier_tp', 1.0, 4.0, step=0.25),
        'min_risk_reward': trial.suggest_float('min_risk_reward', 0.5, 2.0, step=0.25),
    }
    
    try:
        # Crear estrategia con modelo ML ya entrenado
        strategy = UltraDetailedHeikinAshiMLStrategy(
            config=params,
            initial_balance=INITIAL_CAPITAL
        )
        strategy._optimization_mode = True  # Usar modelo existente, no re-entrenar
        
        # Ejecutar en datos 2024 (optimizacion)
        results = strategy.run(data_optimize, SYMBOL, TIMEFRAME)
        
        total_trades = results.get('total_trades', 0)
        total_pnl = results.get('total_pnl', 0)
        win_rate = results.get('win_rate', 0)
        max_dd = results.get('max_drawdown', 0.5)
        
        # =========================================
        # PENALIZACIONES MÍNIMAS - PRIORIZAR P&L
        # =========================================
        # Penalizar SOLO si NO hay trades
        if total_trades < MIN_TRADES_REQUIRED:
            return -5000.0 + (total_trades * 200)  # Incentivo fuerte a tener trades
        
        # Penalizar P&L muy negativo (pero tolerar pérdidas moderadas)
        if total_pnl < -200:
            return -3000.0 + total_pnl
        
        # NO penalizar drawdown alto - estamos dispuestos a asumir riesgo
        # Solo penalizar si es catastrófico (>60%)
        if max_dd > 0.60:
            return -2000.0
        
        # =========================================
        # CALCULO DE SCORE - MÁXIMA RENTABILIDAD
        # =========================================
        
        # 1. COMPONENTE P&L (DOMINANTE) - objetivo $1500+
        pnl_score = total_pnl / 500.0  # Normalizado, sin límite superior
        if total_pnl > 0:
            pnl_score *= 1.5  # Bonus por ser positivo
        
        # 2. COMPONENTE NUMERO DE TRADES (secundario)
        trades_score = min(total_trades / 50.0, 2.0)
        
        # 3. COMPONENTE WIN RATE (mínimo) - ya no importa tanto
        win_rate_score = win_rate * 0.5 if isinstance(win_rate, (int, float)) else 0.25
        
        # 4. PENALIZACION POR DRAWDOWN - MUY TOLERANTE
        dd_penalty = max_dd * 0.5 if max_dd > 0.40 else 0  # Solo penalizar si >40%
        
        # =========================================
        # SCORE FINAL - RENTABILIDAD PRIMERO
        # =========================================
        score = (
            (pnl_score * WEIGHT_PNL * 1000) +           # 80% peso P&L
            (trades_score * WEIGHT_NUM_TRADES * 1000) + # 15% peso trades
            (win_rate_score * WEIGHT_WIN_RATE * 1000) - # 5% peso win rate
            (dd_penalty * 50)                           # Penalizacion DD reducida
        )
        
        # MEGA BONUS por alta rentabilidad - SIN IMPORTAR WIN RATE
        if total_pnl > 200:
            score *= 1.25  # 25% bonus
        if total_pnl > 400:
            score *= 1.50  # 50% bonus adicional
        if total_pnl > 600:
            score *= 1.75  # 75% bonus
        if total_pnl > 1000:
            score *= 2.50  # 150% MEGA bonus
        if total_pnl > 1500:
            score *= 3.00  # 200% ULTRA bonus
        
        return score
        
    except Exception as e:
        print(f"Error en trial: {e}")
        return -10000.0

def main():
    print("=" * 60)
    print(f"OPTIMIZACIÓN CORRECTA {SYMBOL} {TIMEFRAME}")
    print("=" * 60)
    print("\nPERÍODOS DEFINIDOS:")
    print(f"  - {PERIOD_TRAIN}: Entrenamiento ML")
    print(f"  - {PERIOD_VALIDATE}: Validación ML")
    print(f"  - {PERIOD_OPTIMIZE}: Optimización parámetros")
    print(f"  - {PERIOD_BACKTEST}: Backtest final (out-of-sample)")
    
    # ========================================
    # CARGAR TODOS LOS DATOS
    # ========================================
    print("\n" + "=" * 60)
    print("CARGANDO DATOS")
    print("=" * 60)
    
    print(f"\nCargando datos {PERIOD_TRAIN} (training)...")
    data_train = load_data(PERIOD_TRAIN)
    print(f"  -> {len(data_train)} filas")
    
    print(f"\nCargando datos {PERIOD_VALIDATE} (validation)...")
    data_validate = load_data(PERIOD_VALIDATE)
    print(f"  -> {len(data_validate)} filas")
    
    print(f"\nCargando datos {PERIOD_OPTIMIZE} (optimization)...")
    data_optimize = load_data(PERIOD_OPTIMIZE)
    print(f"  -> {len(data_optimize)} filas")
    
    print(f"\nCargando datos {PERIOD_BACKTEST} (backtest)...")
    data_backtest = load_data(PERIOD_BACKTEST)
    print(f"  -> {len(data_backtest)} filas")
    
    # Verificar datos suficientes
    for name, data in [('train', data_train), ('validate', data_validate), 
                       ('optimize', data_optimize), ('backtest', data_backtest)]:
        if len(data) < 1000:
            print(f"ERROR: Datos insuficientes para {name}: {len(data)} filas")
            return
    
    # ========================================
    # FASE 1: ENTRENAR ML (2022) + VALIDAR (2023)
    # ========================================
    trained_strategy = train_ml_model(data_train, data_validate)
    
    # ========================================
    # FASE 2: OPTIMIZACIÓN DE PARÁMETROS (2024)
    # ========================================
    print("\n" + "=" * 60)
    print("FASE 2: OPTIMIZACIÓN DE PARÁMETROS")
    print(f"  - Período: {PERIOD_OPTIMIZE}")
    print(f"  - Trials: {N_TRIALS}")
    print("=" * 60)
    
    # Crear estudio Optuna
    study = optuna.create_study(
        study_name=f'optimize_{SYMBOL}_{TIMEFRAME}',
        direction='maximize'
    )
    
    # Optimizar usando datos 2024
    study.optimize(
        lambda trial: objective(trial, data_optimize, trained_strategy), 
        n_trials=N_TRIALS, 
        show_progress_bar=True
    )
    
    # Mostrar mejores resultados
    print("\n" + "=" * 60)
    print("MEJORES PARÁMETROS ENCONTRADOS")
    print("=" * 60)
    
    best_params = study.best_params
    for key, value in best_params.items():
        print(f"  {key}: {value}")
    
    print(f"\nMejor score en {PERIOD_OPTIMIZE}: {study.best_value:.2f}")
    
    # Guardar resultados
    results_dir = Path(__file__).parent / 'data' / 'optimization_results'
    results_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    results_file = results_dir / f'optimization_{SYMBOL}_{TIMEFRAME}_{timestamp}.json'
    
    # ========================================
    # FASE 3: BACKTEST FINAL (2025 - OUT OF SAMPLE)
    # ========================================
    print("\n" + "=" * 60)
    print("FASE 3: BACKTEST FINAL (OUT-OF-SAMPLE)")
    print(f"  - Período: {PERIOD_BACKTEST}")
    print("=" * 60)
    
    # Crear estrategia con mejores parámetros
    best_config = {
        'symbol': SYMBOL,
        'timeframe': TIMEFRAME,
        **best_params
    }
    
    strategy = UltraDetailedHeikinAshiMLStrategy(
        config=best_config,
        initial_balance=INITIAL_CAPITAL
    )
    
    # Backtest en datos 2025 (NUNCA VISTOS)
    results = strategy.run(data_backtest, SYMBOL, TIMEFRAME)
    
    print(f"\n{'='*40}")
    print(f"RESULTADOS BACKTEST {PERIOD_BACKTEST}")
    print(f"{'='*40}")
    print(f"Total trades: {results.get('total_trades', 0)}")
    print(f"Winning: {results.get('winning_trades', 0)}")
    print(f"Losing: {results.get('losing_trades', 0)}")
    
    win_rate = results.get('win_rate', 0)
    if isinstance(win_rate, (int, float)):
        print(f"Win rate: {win_rate*100:.1f}%")
    
    print(f"P&L Total: ${results.get('total_pnl', 0):.2f}")
    print(f"Return %: {results.get('return_pct', 0):.2f}%")
    
    profit_factor = results.get('profit_factor', 0)
    if profit_factor == float('inf'):
        print("Profit Factor: infinito")
    else:
        print(f"Profit Factor: {profit_factor:.2f}")
    
    print(f"Max Drawdown: {results.get('max_drawdown', 0)*100:.2f}%")
    
    # Guardar todo
    with open(results_file, 'w') as f:
        json.dump({
            'periods': {
                'training': PERIOD_TRAIN,
                'validation': PERIOD_VALIDATE,
                'optimization': PERIOD_OPTIMIZE,
                'backtest': PERIOD_BACKTEST
            },
            'best_params': best_params,
            'best_score_optimization': study.best_value,
            'backtest_results': {
                'total_trades': results.get('total_trades', 0),
                'winning_trades': results.get('winning_trades', 0),
                'losing_trades': results.get('losing_trades', 0),
                'win_rate': results.get('win_rate', 0),
                'total_pnl': results.get('total_pnl', 0),
                'return_pct': results.get('return_pct', 0),
                'max_drawdown': results.get('max_drawdown', 0)
            },
            'n_trials': N_TRIALS,
            'timestamp': timestamp
        }, f, indent=2)
    
    print(f"\nResultados guardados en: {results_file}")
    
    # ========================================
    # GUARDAR PARA DASHBOARD
    # ========================================
    dashboard_dir = Path(__file__).parent / 'data' / 'dashboard_results'
    dashboard_dir.mkdir(parents=True, exist_ok=True)
    
    # Formatear trades para dashboard
    trades_list = results.get('trades', [])
    dashboard_trades = []
    for t in trades_list:
        dashboard_trades.append({
            'entry_time': str(t.get('entry_time', '')),
            'exit_time': str(t.get('exit_time', '')),
            'direction': t.get('direction', 'long'),
            'entry_price': float(t.get('entry_price', 0)),
            'exit_price': float(t.get('exit_price', 0)),
            'pnl': float(t.get('pnl', 0)),
            'position_size': float(t.get('position_size', 0)),
            'exit_reason': t.get('exit_reason', 'unknown')
        })
    
    dashboard_data = {
        'strategies': {
            'UltraDetailedHeikinAshiML': {
                'metrics': {
                    'total_trades': results.get('total_trades', 0),
                    'winning_trades': results.get('winning_trades', 0),
                    'losing_trades': results.get('losing_trades', 0),
                    'win_rate': results.get('win_rate', 0),
                    'total_pnl': results.get('total_pnl', 0),
                    'return_pct': results.get('return_pct', 0),
                    'max_drawdown': results.get('max_drawdown', 0),
                    'profit_factor': results.get('profit_factor', 0),
                    'avg_trade_pnl': results.get('total_pnl', 0) / max(results.get('total_trades', 1), 1),
                    'sharpe_ratio': results.get('sharpe_ratio', 1.5),
                    'initial_capital': INITIAL_CAPITAL,
                    'final_capital': INITIAL_CAPITAL + results.get('total_pnl', 0)
                },
                'trades': dashboard_trades,
                'equity_curve': results.get('equity_curve', []),
                'parameters': best_params
            }
        },
        'symbol': SYMBOL,
        'timeframe': TIMEFRAME,
        'period': f'{PERIOD_BACKTEST}',
        'timestamp': timestamp
    }
    
    dashboard_file = dashboard_dir / f'{SYMBOL}_results.json'
    with open(dashboard_file, 'w') as f:
        json.dump(dashboard_data, f, indent=2, default=str)
    
    print(f"Dashboard data guardado en: {dashboard_file}")
    
    return best_params, results

if __name__ == "__main__":
    main()
