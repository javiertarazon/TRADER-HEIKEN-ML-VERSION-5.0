# Package for strategies
# 🎯 SISTEMA LIMPIO - Solo estrategia exitosa activa

# Importaciones opcionales para evitar problemas de dependencias
try:
    from .ultra_detailed_heikin_ashi_ml_strategy import UltraDetailedHeikinAshiMLStrategy
    ULTRA_AVAILABLE = True
except (ImportError, RuntimeError, Exception) as e:
    ULTRA_AVAILABLE = False
    UltraDetailedHeikinAshiMLStrategy = None
    # No imprimir error para evitar ruido en el log si no se usa esta estrategia
    print(f"Advertencia: UltraDetailedHeikinAshiMLStrategy no disponible: {e}")

# Lista de exports disponible
__all__ = []
if ULTRA_AVAILABLE:
    __all__.append('UltraDetailedHeikinAshiMLStrategy')
