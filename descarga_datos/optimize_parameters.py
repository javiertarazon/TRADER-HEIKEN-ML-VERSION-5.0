"""
Módulo wrapper para optimización de parámetros
Conecta main.py con el optimizador de estrategia
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from optimizacion.strategy_optimizer import StrategyOptimizer
from utils.logger import setup_logger
from datetime import datetime

logger = setup_logger('optimize_parameters')


def run_optimization(symbols: list, timeframe: str, n_trials: int = 100, 
                    start_date: str = None, end_date: str = None) -> bool:
    """
    Ejecuta optimización de parámetros usando Optuna
    
    Args:
        symbols: Lista de símbolos a optimizar
        timeframe: Temporalidad
        n_trials: Número de pruebas de optimización
        start_date: Fecha inicial (opcional)
        end_date: Fecha final (opcional)
        
    Returns:
        True si la optimización fue exitosa
    """
    try:
        # ⚠️ PERÍODOS FIJOS - Optimización: Año 2025 completo (ajustado por falta de datos 2024)
        # NO MODIFICAR sin autorización explícita del usuario
        if not start_date:
            start_date = "2025-01-01"
        if not end_date:
            end_date = "2025-12-31"
        
        logger.info(f"🎯 Iniciando optimización para {symbols}")
        logger.info(f"📅 Período: {start_date} a {end_date}")
        logger.info(f"⏰ Timeframe: {timeframe}")
        logger.info(f"🔄 Trials: {n_trials}")
        
        results = {}
        
        for symbol in symbols:
            logger.info(f"\n{'='*50}")
            logger.info(f"Optimizando {symbol}...")
            logger.info(f"{'='*50}")
            
            try:
                optimizer = StrategyOptimizer(
                    symbol=symbol,
                    timeframe=timeframe,
                    start_date=start_date,
                    end_date=end_date,
                    n_trials=n_trials,
                    study_name=f"optimize_{symbol}_{timeframe}"
                )
                
                # Cargar datos
                optimizer.download_data()
                
                # Ejecutar optimización
                best_params = optimizer.run_optimization()
                
                if best_params:
                    results[symbol] = best_params
                    logger.info(f"✅ {symbol}: Mejores parámetros encontrados")
                    logger.info(f"   {best_params}")
                else:
                    logger.warning(f"⚠️ {symbol}: No se encontraron parámetros óptimos")
                    
            except Exception as e:
                logger.error(f"❌ Error optimizando {symbol}: {e}")
                continue
        
        # Resumen final
        logger.info(f"\n{'='*60}")
        logger.info("📊 RESUMEN DE OPTIMIZACIÓN")
        logger.info(f"{'='*60}")
        logger.info(f"Símbolos optimizados: {len(results)}/{len(symbols)}")
        
        for symbol, params in results.items():
            logger.info(f"\n{symbol}:")
            if isinstance(params, dict):
                for key, value in params.items():
                    if isinstance(value, float):
                        logger.info(f"  {key}: {value:.4f}")
                    else:
                        logger.info(f"  {key}: {value}")
        
        return len(results) > 0
        
    except Exception as e:
        logger.error(f"❌ Error en optimización: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    # Test directo
    success = run_optimization(
        symbols=["EURUSD"],
        timeframe="M15",
        n_trials=50
    )
    print(f"Resultado: {'Éxito' if success else 'Falló'}")
