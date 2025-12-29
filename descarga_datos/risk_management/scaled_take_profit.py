"""
Sistema de Take Profit Escalonado

Implementa la gestión de múltiples niveles de take profit para maximizar ganancias
mientras se protege el capital mediante una estrategia de escalonamiento.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from enum import Enum
import logging


class TPLevelStatus(Enum):
    """Estado de cada nivel de take profit"""
    PENDING = "pending"
    HIT = "hit"
    CANCELLED = "cancelled"


@dataclass
class TPLevel:
    """Representa un nivel individual de take profit"""
    level: int  # Nivel (1, 2, 3, etc.)
    price: float  # Precio del take profit
    percentage: float  # Porcentaje del total de la posición a cerrar
    status: TPLevelStatus = TPLevelStatus.PENDING
    hit_time: Optional[pd.Timestamp] = None
    actual_price: Optional[float] = None


class ScaledTakeProfitManager:
    """
    Gestiona el take profit escalonado para operaciones de trading
    
    Estrategia:
    - Divide la posición en múltiples niveles
    - Cada nivel tiene un porcentaje diferente de cierre
    - Los niveles se ajustan dinámicamente según volatilidad
    - Protege ganancias mediante trailing stops parciales
    """
    
    def __init__(self, config: Dict = None):
        self.config = config or {}
        self.logger = logging.getLogger(self.__class__.__name__)
        
        # Configuración por defecto - AJUSTADO PARA FOREX M15
        self.default_levels = self.config.get('levels', 3)
        self.default_distribution = self.config.get('distribution', [0.3, 0.4, 0.3])  # 30%, 40%, 30%
        self.min_rr_ratio = self.config.get('min_risk_reward', 1.5)
        self.atr_multiplier = self.config.get('atr_multiplier', [0.5, 0.75, 1.0])  # BAJADO para TPs más cercanos en FOREX
        self.use_trailing = self.config.get('use_trailing_stop', True)
        self.trailing_atr_multiplier = self.config.get('trailing_atr_multiplier', 0.5)
        
    def calculate_tp_levels(self, 
                          entry_price: float, 
                          stop_loss: float, 
                          atr: float,
                          position_size: float,
                          signal_direction: int,
                          custom_levels: int = None,
                          custom_distribution: List[float] = None) -> List[TPLevel]:
        """
        Calcula los niveles de take profit basados en configuración y volatilidad
        
        Args:
            entry_price: Precio de entrada
            stop_loss: Precio del stop loss
            atr: Average True Range (volatilidad)
            position_size: Tamaño total de la posición
            signal_direction: 1 para BUY, -1 para SELL
            custom_levels: Número personalizado de niveles
            custom_distribution: Distribución personalizada de porcentajes
            
        Returns:
            Lista de TPLevel con los niveles calculados
        """
        
        # Validar parámetros
        if atr <= 0:
            raise ValueError("ATR debe ser mayor que 0")
            
        if entry_price <= 0 or stop_loss <= 0:
            raise ValueError("Precios deben ser mayores que 0")
            
        # Determinar configuración a usar
        num_levels = custom_levels or self.default_levels
        distribution = custom_distribution or self.default_distribution
        
        # Validar distribución
        if abs(sum(distribution) - 1.0) > 0.01:
            raise ValueError("La distribución debe sumar 1.0 (100%)")
            
        if len(distribution) != num_levels:
            raise ValueError("El número de niveles debe coincidir con la distribución")
        
        # Calcular distancia del stop loss
        stop_distance = abs(entry_price - stop_loss)
        
        # Calcular niveles de take profit
        levels = []
        
        for i in range(num_levels):
            level_num = i + 1
            
            # Calcular multiplicador de riesgo/ganancia para este nivel
            rr_multiplier = self.atr_multiplier[i] if i < len(self.atr_multiplier) else self.atr_multiplier[-1]
            
            # Calcular distancia del take profit desde el entry
            tp_distance = stop_distance * rr_multiplier
            
            # Calcular precio del take profit
            if signal_direction > 0:  # BUY
                tp_price = entry_price + tp_distance
            else:  # SELL
                tp_price = entry_price - tp_distance
                
            # Calcular porcentaje de la posición para este nivel
            percentage = distribution[i]
            
            # Crear nivel
            tp_level = TPLevel(
                level=level_num,
                price=tp_price,
                percentage=percentage,
                status=TPLevelStatus.PENDING
            )
            
            levels.append(tp_level)
            
            self.logger.info(f"TP Level {level_num}: {tp_price:.5f} ({percentage*100:.1f}% de posición)")
        
        return levels
    
    def check_tp_levels(self, current_price: float, tp_levels: List[TPLevel], signal_direction: int) -> Tuple[List[TPLevel], List[TPLevel]]:
        """
        Verifica qué niveles de TP han sido alcanzados
        
        Args:
            current_price: Precio actual del mercado
            tp_levels: Lista de niveles de TP a verificar
            signal_direction: 1 para BUY, -1 para SELL
            
        Returns:
            Tupla (niveles_alcanzados, niveles_pendientes_actualizados)
        """
        
        hit_levels = []
        updated_levels = []
        
        for level in tp_levels:
            if level.status == TPLevelStatus.PENDING:
                # Verificar si el nivel fue alcanzado
                if signal_direction > 0:  # BUY
                    if current_price >= level.price:
                        level.status = TPLevelStatus.HIT
                        level.hit_time = pd.Timestamp.now()
                        level.actual_price = current_price
                        hit_levels.append(level)
                        self.logger.info(f"🎯 TP Level {level.level} HIT en {current_price:.5f}")
                else:  # SELL
                    if current_price <= level.price:
                        level.status = TPLevelStatus.HIT
                        level.hit_time = pd.Timestamp.now()
                        level.actual_price = current_price
                        hit_levels.append(level)
                        self.logger.info(f"🎯 TP Level {level.level} HIT en {current_price:.5f}")
            
            updated_levels.append(level)
        
        return hit_levels, updated_levels
    
    def calculate_remaining_position_size(self, tp_levels: List[TPLevel], initial_size: float) -> float:
        """
        Calcula el tamaño de posición restante después de cerrar niveles alcanzados
        
        Args:
            tp_levels: Lista de niveles de TP
            initial_size: Tamaño inicial de la posición
            
        Returns:
            Tamaño de posición restante
        """
        
        closed_percentage = sum(level.percentage for level in tp_levels if level.status == TPLevelStatus.HIT)
        remaining_size = initial_size * (1 - closed_percentage)
        
        return remaining_size
    
    def adjust_levels_for_volatility(self, 
                                     tp_levels: List[TPLevel], 
                                     new_atr: float, 
                                     entry_price: float,
                                     signal_direction: int) -> List[TPLevel]:
        """
        Ajusta dinámicamente los niveles de TP según cambios en la volatilidad
        
        Args:
            tp_levels: Niveles actuales
            new_atr: Nuevo valor de ATR
            entry_price: Precio de entrada
            signal_direction: 1 para BUY, -1 para SELL
            
        Returns:
            Niveles ajustados
        """
        
        # Solo ajustar niveles pendientes
        adjusted_levels = []
        
        for level in tp_levels:
            if level.status == TPLevelStatus.PENDING:
                # Recalcular nivel basado en nueva volatilidad
                level_multiplier = self.atr_multiplier[level.level - 1] if level.level - 1 < len(self.atr_multiplier) else self.atr_multiplier[-1]
                
                # Nueva distancia basada en ATR actualizado
                new_distance = new_atr * level_multiplier
                
                # Ajustar precio del TP
                if signal_direction > 0:  # BUY
                    new_price = entry_price + new_distance
                else:  # SELL
                    new_price = entry_price - new_distance
                
                # Actualizar precio
                level.price = new_price
                
                self.logger.info(f"📈 TP Level {level.level} ajustado a {new_price:.5f} (ATR: {new_atr:.5f})")
            
            adjusted_levels.append(level)
        
        return adjusted_levels
    
    def get_summary(self, tp_levels: List[TPLevel], initial_size: float, entry_price: float) -> Dict:
        """
        Genera un resumen del estado del take profit escalonado
        
        Args:
            tp_levels: Lista de niveles de TP
            initial_size: Tamaño inicial de la posición
            entry_price: Precio de entrada
            
        Returns:
            Diccionario con estadísticas
        """
        
        total_closed = sum(level.percentage for level in tp_levels if level.status == TPLevelStatus.HIT)
        remaining = 1 - total_closed
        
        hit_levels = [level for level in tp_levels if level.status == TPLevelStatus.HIT]
        pending_levels = [level for level in tp_levels if level.status == TPLevelStatus.PENDING]
        
        # Calcular ganancias promedio por nivel
        avg_return_per_level = []
        for level in hit_levels:
            if level.actual_price and entry_price:
                return_pct = abs((level.actual_price - entry_price) / entry_price) * 100
                avg_return_per_level.append(return_pct)
        
        summary = {
            'total_levels': len(tp_levels),
            'hit_levels': len(hit_levels),
            'pending_levels': len(pending_levels),
            'percentage_closed': total_closed * 100,
            'percentage_remaining': remaining * 100,
            'position_remaining': initial_size * remaining,
            'avg_return_per_hit_level': np.mean(avg_return_per_level) if avg_return_per_level else 0,
            'max_return_level': max(avg_return_per_level) if avg_return_per_level else 0,
            'levels_detail': [
                {
                    'level': level.level,
                    'price': level.price,
                    'percentage': level.percentage * 100,
                    'status': level.status.value,
                    'hit_time': level.hit_time.isoformat() if level.hit_time else None
                }
                for level in tp_levels
            ]
        }
        
        return summary