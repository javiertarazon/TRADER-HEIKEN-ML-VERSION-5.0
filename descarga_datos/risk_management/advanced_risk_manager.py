"""
Sistema de gestión de riesgo avanzado para trading automático
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
from enum import Enum
import logging
import MetaTrader5 as mt5

logger = logging.getLogger(__name__)

class RiskLevel(Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    EXTREME = "extreme"

class PositionSizingMethod(Enum):
    FIXED_LOT = "fixed_lot"
    FIXED_RISK = "fixed_risk"
    KELLY_CRITERION = "kelly_criterion"
    VOLATILITY_ADJUSTED = "volatility_adjusted"
    MARTINGALE = "martingale"
    ANTI_MARTINGALE = "anti_martingale"

@dataclass
class RiskMetrics:
    """Métricas de riesgo actuales"""
    account_balance: float
    account_equity: float
    used_margin: float
    free_margin: float
    margin_level: float
    daily_pnl: float
    weekly_pnl: float
    monthly_pnl: float
    max_drawdown: float
    current_drawdown: float
    win_rate: float
    avg_win: float
    avg_loss: float
    profit_factor: float
    sharpe_ratio: float
    var_95: float  # Value at Risk 95%
    expected_shortfall: float

@dataclass
class RiskLimits:
    """Límites de riesgo configurables"""
    max_daily_loss_pct: float = 2.0
    max_weekly_loss_pct: float = 5.0
    max_monthly_loss_pct: float = 10.0
    max_drawdown_pct: float = 20.0
    max_position_size_pct: float = 2.0
    max_total_exposure_pct: float = 10.0
    max_consecutive_losses: int = 5
    max_open_positions: int = 10
    min_margin_level_pct: float = 100.0
    emergency_stop_loss_pct: float = 50.0

@dataclass
class PositionRisk:
    """Riesgo de una posición individual"""
    symbol: str
    size: float
    entry_price: float
    current_price: float
    stop_loss: float
    take_profit: float
    risk_reward_ratio: float
    risk_amount: float  # Monto en riesgo
    potential_loss: float
    potential_gain: float
    time_in_position: timedelta
    volatility_adjusted: bool = False

class AdvancedRiskManager:
    """Gestor de riesgo avanzado con múltiples métodos de protección"""
    
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        self.risk_limits = RiskLimits(**self.config.get('risk_limits', {}))
        self.position_sizing_method = PositionSizingMethod(
            self.config.get('position_sizing_method', 'fixed_risk')
        )
        
        # Estado actual
        self.current_metrics = None
        self.open_positions: List[PositionRisk] = []
        self.trade_history: List[Dict] = []
        self.daily_trades: List[Dict] = []
        self.weekly_trades: List[Dict] = []
        self.monthly_trades: List[Dict] = []
        
        # Rastreadores de rendimiento
        self.daily_pnl = 0.0
        self.weekly_pnl = 0.0
        self.monthly_pnl = 0.0
        self.max_drawdown = 0.0
        self.peak_balance = 0.0
        self.consecutive_losses = 0
        self.consecutive_wins = 0
        
        # Parámetros de modelos
        self.kelly_fraction = 0.25  # Fracción conservadora de Kelly
        self.volatility_window = 20  # Período para cálculo de volatilidad
        self.correlation_threshold = 0.7  # Umbral de correlación para diversificación
        
        # Alertas y notificaciones
        self.risk_alerts: List[str] = []
        self.emergency_mode = False
        
        # Datos históricos para análisis
        self.price_history: Dict[str, List[float]] = {}
        self.risk_history: List[RiskMetrics] = []
        
        logger.info("AdvancedRiskManager inicializado")
    
    def update_account_state(self, account_info: Dict[str, Any]):
        """Actualizar estado de la cuenta"""
        try:
            self.current_metrics = RiskMetrics(
                account_balance=account_info.get('balance', 0),
                account_equity=account_info.get('equity', 0),
                used_margin=account_info.get('margin', 0),
                free_margin=account_info.get('margin_free', 0),
                margin_level=account_info.get('margin_level', 0),
                daily_pnl=self.daily_pnl,
                weekly_pnl=self.weekly_pnl,
                monthly_pnl=self.monthly_pnl,
                max_drawdown=self.max_drawdown,
                current_drawdown=self._calculate_current_drawdown(account_info.get('equity', 0)),
                win_rate=self._calculate_win_rate(),
                avg_win=self._calculate_avg_win(),
                avg_loss=self._calculate_avg_loss(),
                profit_factor=self._calculate_profit_factor(),
                sharpe_ratio=self._calculate_sharpe_ratio(),
                var_95=self._calculate_var_95(),
                expected_shortfall=self._calculate_expected_shortfall()
            )
            
            # Actualizar drawdown máximo
            current_equity = account_info.get('equity', 0)
            if current_equity > self.peak_balance:
                self.peak_balance = current_equity
            
            current_dd = self._calculate_current_drawdown(current_equity)
            if current_dd > self.max_drawdown:
                self.max_drawdown = current_dd
            
            # Verificar límites de riesgo
            self._check_risk_limits()
            
            # Guardar historial
            self.risk_history.append(self.current_metrics)
            
            # Mantener tamaño razonable del historial
            if len(self.risk_history) > 1000:
                self.risk_history = self.risk_history[-500:]
            
        except Exception as e:
            logger.error(f"Error actualizando estado de cuenta: {e}")
    
    def _calculate_current_drawdown(self, current_equity: float) -> float:
        """Calcular drawdown actual"""
        if self.peak_balance == 0:
            return 0.0
        return (self.peak_balance - current_equity) / self.peak_balance * 100
    
    def _calculate_win_rate(self) -> float:
        """Calcular tasa de ganancia"""
        if not self.trade_history:
            return 0.0
        
        winning_trades = sum(1 for trade in self.trade_history if trade.get('profit', 0) > 0)
        return winning_trades / len(self.trade_history) * 100 if self.trade_history else 0.0
    
    def _calculate_avg_win(self) -> float:
        """Calcular ganancia promedio"""
        winning_trades = [trade['profit'] for trade in self.trade_history if trade.get('profit', 0) > 0]
        return np.mean(winning_trades) if winning_trades else 0.0
    
    def _calculate_avg_loss(self) -> float:
        """Calcular pérdida promedio"""
        losing_trades = [trade['profit'] for trade in self.trade_history if trade.get('profit', 0) < 0]
        return np.mean(losing_trades) if losing_trades else 0.0
    
    def _calculate_profit_factor(self) -> float:
        """Calcular factor de ganancia"""
        if not self.trade_history:
            return 0.0
        
        gross_profit = sum(trade['profit'] for trade in self.trade_history if trade.get('profit', 0) > 0)
        gross_loss = abs(sum(trade['profit'] for trade in self.trade_history if trade.get('profit', 0) < 0))
        
        return gross_profit / gross_loss if gross_loss > 0 else float('inf')
    
    def _calculate_sharpe_ratio(self) -> float:
        """Calcular ratio de Sharpe"""
        if len(self.trade_history) < 2:
            return 0.0
        
        returns = [trade['profit'] for trade in self.trade_history]
        if not returns:
            return 0.0
        
        avg_return = np.mean(returns)
        std_return = np.std(returns)
        
        return (avg_return / std_return) * np.sqrt(252) if std_return > 0 else 0.0  # Anualizado
    
    def _calculate_var_95(self) -> float:
        """Calcular Value at Risk al 95%"""
        if not self.trade_history:
            return 0.0
        
        profits = [trade['profit'] for trade in self.trade_history]
        return np.percentile(profits, 5)  # Percentil 5 (pérdida)
    
    def _calculate_expected_shortfall(self) -> float:
        """Calcular Expected Shortfall (CVaR)"""
        if not self.trade_history:
            return 0.0
        
        profits = [trade['profit'] for trade in self.trade_history]
        var_95 = np.percentile(profits, 5)
        tail_losses = [p for p in profits if p <= var_95]
        
        return np.mean(tail_losses) if tail_losses else var_95
    
    def _check_risk_limits(self):
        """Verificar límites de riesgo"""
        if not self.current_metrics:
            return
        
        self.risk_alerts = []
        
        # Verificar límites de pérdida
        if abs(self.daily_pnl) > (self.current_metrics.account_balance * self.risk_limits.max_daily_loss_pct / 100):
            self.risk_alerts.append(f"Límite diario excedido: {abs(self.daily_pnl):.2f}")
            self.emergency_mode = True
        
        if abs(self.weekly_pnl) > (self.current_metrics.account_balance * self.risk_limits.max_weekly_loss_pct / 100):
            self.risk_alerts.append(f"Límite semanal excedido: {abs(self.weekly_pnl):.2f}")
            self.emergency_mode = True
        
        if abs(self.monthly_pnl) > (self.current_metrics.account_balance * self.risk_limits.max_monthly_loss_pct / 100):
            self.risk_alerts.append(f"Límite mensual excedido: {abs(self.monthly_pnl):.2f}")
            self.emergency_mode = True
        
        # Verificar drawdown
        if self.current_metrics.current_drawdown > self.risk_limits.max_drawdown_pct:
            self.risk_alerts.append(f"Drawdown máximo excedido: {self.current_metrics.current_drawdown:.2f}%")
            self.emergency_mode = True
        
        # Verificar nivel de margen
        if self.current_metrics.margin_level < self.risk_limits.min_margin_level_pct:
            self.risk_alerts.append(f"Nivel de margen bajo: {self.current_metrics.margin_level:.2f}%")
            self.emergency_mode = True
        
        # Verificar pérdidas consecutivas
        if self.consecutive_losses >= self.risk_limits.max_consecutive_losses:
            self.risk_alerts.append(f"Máximo de pérdidas consecutivas alcanzado: {self.consecutive_losses}")
            self.emergency_mode = True
        
        # Verificar número de posiciones abiertas
        if len(self.open_positions) >= self.risk_limits.max_open_positions:
            self.risk_alerts.append(f"Máximo de posiciones abiertas alcanzado: {len(self.open_positions)}")
    
    def calculate_position_size(self, symbol: str, entry_price: float, 
                              stop_loss: float, account_balance: float,
                              volatility: Optional[float] = None,
                              confidence: Optional[float] = None) -> float:
        """Calcular tamaño de posición óptimo"""
        
        if self.emergency_mode:
            logger.warning("Modo de emergencia activado - posición size = 0")
            return 0.0
        
        # Verificar límites generales
        if len(self.open_positions) >= self.risk_limits.max_open_positions:
            logger.warning("Máximo de posiciones abiertas alcanzado")
            return 0.0
        
        method = self.position_sizing_method
        
        if method == PositionSizingMethod.FIXED_LOT:
            return self._calculate_fixed_lot_size()
        elif method == PositionSizingMethod.FIXED_RISK:
            return self._calculate_fixed_risk_size(entry_price, stop_loss, account_balance)
        elif method == PositionSizingMethod.KELLY_CRITERION:
            return self._calculate_kelly_size(volatility, confidence)
        elif method == PositionSizingMethod.VOLATILITY_ADJUSTED:
            return self._calculate_volatility_adjusted_size(volatility, entry_price, stop_loss, account_balance)
        elif method == PositionSizingMethod.MARTINGALE:
            return self._calculate_martingale_size(account_balance)
        elif method == PositionSizingMethod.ANTI_MARTINGALE:
            return self._calculate_anti_martingale_size(account_balance)
        
        return 0.1  # Tamaño por defecto (mini lote)
    
    def _calculate_fixed_lot_size(self) -> float:
        """Tamaño de lote fijo"""
        fixed_size = self.config.get('fixed_lot_size', 0.1)
        return min(fixed_size, self.risk_limits.max_position_size_pct / 100 * self.current_metrics.account_balance / 1000)
    
    def _calculate_fixed_risk_size(self, entry_price: float, stop_loss: float, 
                                 account_balance: float) -> float:
        """Tamaño basado en riesgo fijo por trade"""
        risk_per_trade = self.risk_limits.max_position_size_pct / 100 * account_balance
        
        # Calcular distancia al stop loss en pips
        sl_distance = abs(entry_price - stop_loss) / 0.0001  # Convertir a pips
        
        if sl_distance == 0:
            return 0.0
        
        # Valor por pip para el tamaño de lote
        pip_value_per_lot = 10  # $10 por lote estándar para EURUSD
        
        # Calcular tamaño de lote
        lot_size = risk_per_trade / (sl_distance * pip_value_per_lot)
        
        # Aplicar límites
        max_lot = self.risk_limits.max_position_size_pct / 100 * account_balance / 1000
        return min(lot_size, max_lot)
    
    def _calculate_kelly_size(self, volatility: Optional[float], confidence: Optional[float]) -> float:
        """Tamaño basado en criterio de Kelly"""
        if not self.trade_history or len(self.trade_history) < 10:
            logger.warning("Historia insuficiente para Kelly - usando riesgo fijo")
            return 0.1
        
        # Calcular probabilidades históricas
        wins = [t['profit'] for t in self.trade_history if t.get('profit', 0) > 0]
        losses = [t['profit'] for t in self.trade_history if t.get('profit', 0) < 0]
        
        if not wins or not losses:
            return 0.1
        
        p = len(wins) / len(self.trade_history)  # Probabilidad de ganar
        avg_win = np.mean(wins)
        avg_loss = abs(np.mean(losses))
        
        # Fórmula de Kelly: f = (p*b - q) / b
        # donde p = probabilidad de ganar, q = probabilidad de perder, b = razón ganancia/pérdida
        q = 1 - p
        b = avg_win / avg_loss if avg_loss > 0 else 1.0
        
        if b == 0:
            return 0.0
        
        kelly_fraction = (p * b - q) / b
        
        # Aplicar fracción conservadora
        kelly_fraction = max(0, min(kelly_fraction, self.kelly_fraction))
        
        # Ajustar por volatilidad si está disponible
        if volatility:
            vol_adjustment = 1.0 / (1.0 + volatility)
            kelly_fraction *= vol_adjustment
        
        # Ajustar por confianza del modelo si está disponible
        if confidence:
            kelly_fraction *= confidence
        
        # Convertir a tamaño de lote
        account_balance = self.current_metrics.account_balance if self.current_metrics else 10000
        return kelly_fraction * account_balance / 1000  # Asumiendo $1000 por lote estándar
    
    def _calculate_volatility_adjusted_size(self, volatility: Optional[float], 
                                           entry_price: float, stop_loss: float,
                                           account_balance: float) -> float:
        """Tamaño ajustado por volatilidad"""
        if not volatility:
            # Calcular volatilidad histórica si no se proporciona
            volatility = self._calculate_historical_volatility()
        
        # ATR-based position sizing
        atr = volatility  # Asumiendo que volatility es ATR
        base_risk = self.risk_limits.max_position_size_pct / 100 * account_balance
        
        # Ajustar riesgo por volatilidad
        # Menos tamaño en mercados más volátiles
        vol_factor = 1.0 / (1.0 + atr / entry_price)
        adjusted_risk = base_risk * vol_factor
        
        # Calcular tamaño de lote basado en riesgo ajustado
        sl_distance = abs(entry_price - stop_loss) / 0.0001
        if sl_distance == 0:
            return 0.0
        
        pip_value_per_lot = 10
        lot_size = adjusted_risk / (sl_distance * pip_value_per_lot)
        
        return lot_size
    
    def _calculate_historical_volatility(self, window: int = 20) -> float:
        """Calcular volatilidad histórica"""
        # Implementación simplificada - debería usar datos históricos del símbolo
        return 0.01  # 1% como valor por defecto
    
    def _calculate_martingale_size(self, account_balance: float) -> float:
        """Tamaño Martingale (aumentar después de pérdidas)"""
        if self.consecutive_losses == 0:
            return 0.1
        
        # Multiplicador de Martingale: 2^consecutive_losses
        multiplier = min(2 ** self.consecutive_losses, 8)  # Máximo 8x
        base_size = 0.1
        
        return base_size * multiplier
    
    def _calculate_anti_martingale_size(self, account_balance: float) -> float:
        """Tamaño Anti-Martingale (aumentar después de ganancias)"""
        if self.consecutive_wins == 0:
            return 0.1
        
        # Multiplicador Anti-Martingale
        multiplier = min(1.5 ** self.consecutive_wins, 4)  # Máximo 4x
        base_size = 0.1
        
        return base_size * multiplier
    
    def calculate_dynamic_stop_loss(self, entry_price: float, atr: float,
                                   volatility: Optional[float] = None,
                                   time_frame: str = "4h") -> float:
        """Calcular stop loss dinámico basado en volatilidad"""
        
        # Multiplicadores ATR según timeframe
        atr_multipliers = {
            "1m": 0.5, "5m": 1.0, "15m": 1.5, "30m": 2.0,
            "1h": 2.5, "4h": 3.0, "1d": 4.0, "1w": 5.0
        }
        
        multiplier = atr_multipliers.get(time_frame, 3.0)
        
        # Ajustar por volatilidad de mercado
        if volatility:
            vol_factor = 1.0 + volatility
            multiplier *= vol_factor
        
        # Calcular distancia de stop loss
        sl_distance = atr * multiplier
        
        # Aplicar límites mínimos y máximos
        min_sl_distance = entry_price * 0.001  # 0.1% mínimo
        max_sl_distance = entry_price * 0.05   # 5% máximo
        
        sl_distance = max(min_sl_distance, min(sl_distance, max_sl_distance))
        
        # Para posición larga, stop loss por debajo del entry
        # Para posición corta, stop loss por encima del entry
        # (Esta lógica debe ser manejada por el llamador)
        
        return sl_distance
    
    def calculate_dynamic_take_profit(self, entry_price: float, stop_loss_distance: float,
                                      risk_reward_ratio: float = 2.0) -> float:
        """Calcular take profit dinámico"""
        
        # Ajustar ratio según condiciones de mercado
        adjusted_ratio = risk_reward_ratio
        
        if self.current_metrics:
            # Aumentar ratio si win rate es alta
            if self.current_metrics.win_rate > 60:
                adjusted_ratio = min(risk_reward_ratio * 1.2, 5.0)
            # Disminuir ratio si win rate es baja
            elif self.current_metrics.win_rate < 40:
                adjusted_ratio = max(risk_reward_ratio * 0.8, 1.0)
        
        # Calcular distancia de take profit
        tp_distance = stop_loss_distance * adjusted_ratio
        
        return tp_distance
    
    def assess_trade_risk(self, symbol: str, entry_price: float, 
                         stop_loss: float, take_profit: float,
                         position_size: float, market_data: Dict) -> Dict[str, Any]:
        """Evaluar riesgo de una operación propuesta"""
        
        risk_assessment = {
            'approved': True,
            'risk_level': RiskLevel.LOW,
            'warnings': [],
            'recommendations': [],
            'risk_metrics': {}
        }
        
        # Calcular métricas de riesgo
        risk_amount = abs(entry_price - stop_loss) * position_size * 100000  # Valor en USD
        potential_gain = abs(take_profit - entry_price) * position_size * 100000
        risk_reward = potential_gain / risk_amount if risk_amount > 0 else 0
        
        risk_assessment['risk_metrics'] = {
            'risk_amount': risk_amount,
            'potential_gain': potential_gain,
            'risk_reward_ratio': risk_reward,
            'risk_pct_of_account': (risk_amount / self.current_metrics.account_balance * 100) if self.current_metrics else 0
        }
        
        # Evaluar riesgo
        if risk_amount > self.risk_limits.max_position_size_pct / 100 * self.current_metrics.account_balance:
            risk_assessment['approved'] = False
            risk_assessment['warnings'].append("Riesgo por posición excede el límite")
        
        if risk_reward < 1.0:
            risk_assessment['warnings'].append("Ratio riesgo/recompensa bajo")
        
        if self.current_metrics and self.current_metrics.current_drawdown > 15:
            risk_assessment['warnings'].append("Drawdown actual elevado")
        
        # Determinar nivel de riesgo
        if risk_amount > self.risk_limits.max_position_size_pct / 100 * self.current_metrics.account_balance * 0.8:
            risk_assessment['risk_level'] = RiskLevel.HIGH
        elif risk_reward < 1.5:
            risk_assessment['risk_level'] = RiskLevel.MEDIUM
        elif self.current_metrics and self.current_metrics.current_drawdown > 10:
            risk_assessment['risk_level'] = RiskLevel.MEDIUM
        
        # Recomendaciones
        if risk_reward < 1.5:
            risk_assessment['recommendations'].append("Considerar mejorar ratio riesgo/recompensa")
        
        if position_size > 0.5:
            risk_assessment['recommendations'].append("Considerar reducir tamaño de posición")
        
        return risk_assessment
    
    def update_position_risk(self, position: PositionRisk):
        """Actualizar riesgo de una posición existente"""
        # Actualizar tiempo en posición
        position.time_in_position = datetime.now() - datetime.now()  # Placeholder
        
        # Recalcular métricas de riesgo
        current_price = position.current_price
        position.potential_loss = abs(position.entry_price - position.stop_loss) * position.size * 100000
        position.potential_gain = abs(position.take_profit - position.entry_price) * position.size * 100000
        
        if current_price:
            unrealized_pnl = (current_price - position.entry_price) * position.size * 100000
            if position.symbol.startswith('EUR') and 'sell' in position.symbol.lower():
                unrealized_pnl *= -1
            
            # Actualizar riesgo actual
            if unrealized_pnl < 0:
                position.risk_amount = abs(unrealized_pnl)
    
    def get_portfolio_risk(self) -> Dict[str, Any]:
        """Obtener riesgo total del portafolio"""
        if not self.current_metrics:
            return {}
        
        total_risk = sum(pos.risk_amount for pos in self.open_positions)
        total_exposure = sum(pos.size for pos in self.open_positions)
        
        # Calcular correlación entre posiciones (simplificado)
        correlation_risk = self._calculate_portfolio_correlation()
        
        portfolio_risk = {
            'total_risk_amount': total_risk,
            'total_exposure_lots': total_exposure,
            'risk_pct_of_account': (total_risk / self.current_metrics.account_balance * 100),
            'exposure_pct_of_account': (total_exposure * 100000 / self.current_metrics.account_balance * 100),
            'correlation_risk': correlation_risk,
            'risk_level': self._assess_portfolio_risk_level(total_risk, correlation_risk),
            'var_portfolio': self._calculate_portfolio_var(),
            'recommendations': self._generate_portfolio_recommendations(total_risk, correlation_risk)
        }
        
        return portfolio_risk
    
    def _calculate_portfolio_correlation(self) -> float:
        """Calcular riesgo de correlación del portafolio (simplificado)"""
        if len(self.open_positions) < 2:
            return 0.0
        
        # Asumir alta correlación si todas son del mismo tipo
        forex_positions = [pos for pos in self.open_positions if len(pos.symbol) == 6]
        if len(forex_positions) > 1:
            # Verificar si todas son pares mayores
            major_pairs = ['EURUSD', 'GBPUSD', 'USDJPY', 'USDCHF', 'AUDUSD', 'USDCAD', 'NZDUSD']
            if all(any(major in pos.symbol for major in major_pairs) for pos in forex_positions):
                return 0.7  # Alta correlación
        
        return 0.3  # Correlación moderada por defecto
    
    def _assess_portfolio_risk_level(self, total_risk: float, correlation_risk: float) -> RiskLevel:
        """Evaluar nivel de riesgo del portafolio"""
        risk_pct = total_risk / self.current_metrics.account_balance * 100 if self.current_metrics else 0
        
        if risk_pct > self.risk_limits.max_total_exposure_pct * 0.8 or correlation_risk > 0.8:
            return RiskLevel.EXTREME
        elif risk_pct > self.risk_limits.max_total_exposure_pct * 0.6 or correlation_risk > 0.6:
            return RiskLevel.HIGH
        elif risk_pct > self.risk_limits.max_total_exposure_pct * 0.4:
            return RiskLevel.MEDIUM
        else:
            return RiskLevel.LOW
    
    def _calculate_portfolio_var(self) -> float:
        """Calcular VaR del portafolio"""
        if not self.open_positions:
            return 0.0
        
        # VaR simplificado basado en riesgo individual
        individual_vars = [pos.risk_amount * 0.95 for pos in self.open_positions]  # 95% VaR
        return sum(individual_vars)
    
    def _generate_portfolio_recommendations(self, total_risk: float, correlation_risk: float) -> List[str]:
        """Generar recomendaciones para el portafolio"""
        recommendations = []
        
        risk_pct = total_risk / self.current_metrics.account_balance * 100 if self.current_metrics else 0
        
        if risk_pct > self.risk_limits.max_total_exposure_pct * 0.8:
            recommendations.append("Reducir exposición total del portafolio")
        
        if correlation_risk > 0.7:
            recommendations.append("Diversificar instrumentos para reducir correlación")
        
        if len(self.open_positions) > self.risk_limits.max_open_positions * 0.8:
            recommendations.append("Considerar consolidar posiciones")
        
        return recommendations
    
    def execute_emergency_stop(self) -> List[str]:
        """Ejecutar parada de emergencia"""
        actions = []
        
        self.emergency_mode = True
        
        # Cerrar todas las posiciones
        for position in self.open_positions:
            actions.append(f"Cerrar posición {position.symbol} - {position.size} lotes")
        
        # Detener nuevas operaciones
        actions.append("Bloquear nuevas operaciones")
        
        # Enviar alertas
        self.risk_alerts.append("PARADA DE EMERGENCIA EJECUTADA")
        
        logger.critical("EMERGENCY STOP EXECUTED")
        
        return actions
    
    def get_risk_report(self) -> Dict[str, Any]:
        """Obtener reporte completo de riesgo"""
        if not self.current_metrics:
            return {"error": "No hay métricas de riesgo disponibles"}
        
        portfolio_risk = self.get_portfolio_risk()
        
        return {
            "timestamp": datetime.now().isoformat(),
            "account_metrics": {
                "balance": self.current_metrics.account_balance,
                "equity": self.current_metrics.account_equity,
                "margin_level": self.current_metrics.margin_level,
                "drawdown": self.current_metrics.current_drawdown,
                "daily_pnl": self.daily_pnl,
                "weekly_pnl": self.weekly_pnl,
                "monthly_pnl": self.monthly_pnl
            },
            "performance_metrics": {
                "win_rate": self.current_metrics.win_rate,
                "avg_win": self.current_metrics.avg_win,
                "avg_loss": self.current_metrics.avg_loss,
                "profit_factor": self.current_metrics.profit_factor,
                "sharpe_ratio": self.current_metrics.sharpe_ratio
            },
            "risk_metrics": {
                "var_95": self.current_metrics.var_95,
                "expected_shortfall": self.current_metrics.expected_shortfall,
                "max_drawdown": self.max_drawdown
            },
            "portfolio_risk": portfolio_risk,
            "open_positions": len(self.open_positions),
            "alerts": self.risk_alerts,
            "emergency_mode": self.emergency_mode,
            "recommendations": self._generate_overall_recommendations()
        }
    
    def _generate_overall_recommendations(self) -> List[str]:
        """Generar recomendaciones generales"""
        recommendations = []
        
        if self.emergency_mode:
            recommendations.append("Modo de emergencia activo - revisar estrategia")
        
        if self.current_metrics:
            if self.current_metrics.current_drawdown > 15:
                recommendations.append("Drawdown elevado - considerar reducir riesgo")
            
            if self.current_metrics.win_rate < 40:
                recommendations.append("Win rate bajo - revisar señales de entrada")
            
            if self.current_metrics.profit_factor < 1.0:
                recommendations.append("Factor de ganancia bajo - mejorar gestión de trades")
        
        return recommendations
    
    def reset_daily_limits(self):
        """Resetear límites diarios"""
        self.daily_pnl = 0.0
        self.daily_trades = []
        self.emergency_mode = False
        logger.info("Límites diarios reseteados")
    
    def reset_weekly_limits(self):
        """Resetear límites semanales"""
        self.weekly_pnl = 0.0
        self.weekly_trades = []
        logger.info("Límites semanales reseteados")
    
    def reset_monthly_limits(self):
        """Resetear límites mensuales"""
        self.monthly_pnl = 0.0
        self.monthly_trades = []
        logger.info("Límites mensuales reseteados")


# Funciones auxiliares
def create_risk_manager(config: Dict[str, Any] = None) -> AdvancedRiskManager:
    """Crear instancia de AdvancedRiskManager"""
    return AdvancedRiskManager(config)

def calculate_position_size_with_risk(risk_manager: AdvancedRiskManager, 
                                   symbol: str, entry_price: float,
                                   stop_loss: float, account_balance: float,
                                   **kwargs) -> float:
    """Calcular tamaño de posición con gestión de riesgo"""
    return risk_manager.calculate_position_size(
        symbol, entry_price, stop_loss, account_balance, **kwargs
    )