"""
Sistema de backtesting avanzado con simulación realista para MT5
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional, Tuple
import logging
from dataclasses import dataclass
from enum import Enum

# Importar MetaTrader5 si está disponible (opcional)
try:
    import MetaTrader5 as mt5
    MT5_AVAILABLE = True
except ImportError:
    mt5 = None
    MT5_AVAILABLE = False

logger = logging.getLogger(__name__)

class OrderType(Enum):
    BUY = "buy"
    SELL = "sell"
    BUY_LIMIT = "buy_limit"
    SELL_LIMIT = "sell_limit"
    BUY_STOP = "buy_stop"
    SELL_STOP = "sell_stop"

class OrderStatus(Enum):
    PENDING = "pending"
    OPEN = "open"
    CLOSED = "closed"
    CANCELLED = "cancelled"
    REJECTED = "rejected"

@dataclass
class BacktestOrder:
    """Representa una orden en el backtesting"""
    ticket: int
    symbol: str
    order_type: OrderType
    lots: float
    open_price: float
    open_time: datetime
    close_price: Optional[float] = None
    close_time: Optional[datetime] = None
    sl: Optional[float] = None
    tp: Optional[float] = None
    commission: float = 0.0
    swap: float = 0.0
    profit: float = 0.0
    status: OrderStatus = OrderStatus.OPEN
    magic_number: int = 0
    comment: str = ""
    slippage: float = 0.0
    spread_at_open: float = 0.0

@dataclass
class BacktestConfig:
    """Configuración del backtesting"""
    initial_balance: float = 10000.0
    leverage: float = 100.0
    commission_per_lot: float = 7.0  # USD por lote
    spread_model: str = "dynamic"  # dynamic, fixed, real
    slippage_model: str = "volatility"  # volatility, fixed, real
    swap_enabled: bool = True
    margin_call_level: float = 0.5  # 50%
    stop_out_level: float = 0.2  # 20%
    max_spread: float = 50.0  # pips máximos
    max_slippage: float = 5.0  # pips máximos
    min_lot_size: float = 0.01
    max_lot_size: float = 100.0
    lot_step: float = 0.01

class AdvancedBacktestEngine:
    """Motor de backtesting avanzado con simulación realista"""
    
    def __init__(self, config: BacktestConfig = None):
        self.config = config or BacktestConfig()
        self.orders: List[BacktestOrder] = []
        self.history: List[BacktestOrder] = []
        self.balance = self.config.initial_balance
        self.equity = self.balance
        self.margin_used = 0.0
        self.free_margin = self.balance
        self.max_drawdown = 0.0
        self.max_balance = self.balance
        self.ticket_counter = 1000000
        self.current_data = None
        self.spread_model_params = {}
        self.slippage_model_params = {}
        
        # Estadísticas
        self.stats = {
            'total_trades': 0,
            'winning_trades': 0,
            'losing_trades': 0,
            'total_pips': 0,
            'total_profit': 0,
            'total_commission': 0,
            'total_swap': 0,
            'max_consecutive_wins': 0,
            'max_consecutive_losses': 0,
            'largest_win': 0,
            'largest_loss': 0,
            'avg_win': 0,
            'avg_loss': 0,
            'profit_factor': 0,
            'recovery_factor': 0,
            'sharpe_ratio': 0,
            'sortino_ratio': 0,
            'expectancy': 0
        }
        
        # Series temporales para cálculos avanzados
        self.equity_curve = []
        self.balance_curve = []
        self.drawdown_curve = []
        
    def set_market_data(self, data: pd.DataFrame):
        """Establecer datos de mercado para el backtesting"""
        self.current_data = data.copy()
        
        # Calcular parámetros del modelo de spreads
        if self.config.spread_model == "dynamic":
            self._calculate_spread_model()
            
        # Calcular parámetros del modelo de slippage
        if self.config.slippage_model == "volatility":
            self._calculate_slippage_model()
    
    def _calculate_spread_model(self):
        """Calcular modelo de spreads basado en volatilidad y hora"""
        if self.current_data is None:
            return
            
        # Calcular volatilidad por hora
        self.current_data['hour'] = pd.to_datetime(self.current_data.index).hour
        self.current_data['atr'] = self._calculate_atr(self.current_data, 14)
        
        # Agrupar por hora y calcular estadísticas
        hourly_stats = self.current_data.groupby('hour').agg({
            'atr': 'mean',
            'high': 'max',
            'low': 'min'
        }).reset_index()
        
        # Modelo de spread: base + factor de volatilidad
        base_spread = 1.0  # pips base
        vol_factor = 0.1  # factor de volatilidad
        
        self.spread_model_params = {
            'base_spread': base_spread,
            'vol_factor': vol_factor,
            'hourly_multipliers': {}
        }
        
        for _, row in hourly_stats.iterrows():
            hour = int(row['hour'])
            # Multiplicador basado en volatilidad (0.5x a 3.0x)
            multiplier = 0.5 + (row['atr'] / self.current_data['atr'].mean()) * 2.5
            multiplier = max(0.5, min(3.0, multiplier))
            self.spread_model_params['hourly_multipliers'][hour] = multiplier
    
    def _calculate_slippage_model(self):
        """Calcular modelo de slippage basado en volatilidad"""
        if self.current_data is None:
            return
            
        # Calcular volatilidad de corto plazo
        self.current_data['short_vol'] = self.current_data['close'].rolling(5).std()
        self.current_data['long_vol'] = self.current_data['close'].rolling(20).std()
        
        # Modelo de slippage
        base_slippage = 0.5  # pips base
        vol_threshold = 1.5  # umbral de volatilidad
        
        self.slippage_model_params = {
            'base_slippage': base_slippage,
            'vol_threshold': vol_threshold,
            'max_slippage': self.config.max_slippage
        }
    
    def _calculate_atr(self, data: pd.DataFrame, period: int = 14) -> pd.Series:
        """Calcular Average True Range"""
        high_low = data['high'] - data['low']
        high_close = np.abs(data['high'] - data['close'].shift())
        low_close = np.abs(data['low'] - data['close'].shift())
        
        true_range = np.maximum(high_low, np.maximum(high_close, low_close))
        atr = true_range.rolling(window=period).mean()
        
        return atr
    
    def get_current_spread(self, timestamp: datetime) -> float:
        """Obtener spread actual basado en el modelo"""
        if self.config.spread_model == "fixed":
            return self.config.max_spread / 2  # Spread fijo medio
            
        elif self.config.spread_model == "dynamic":
            hour = timestamp.hour
            multiplier = self.spread_model_params['hourly_multipliers'].get(hour, 1.0)
            base_spread = self.spread_model_params['base_spread']
            return base_spread * multiplier
            
        elif self.config.spread_model == "real":
            # Usar spread real de los datos si está disponible
            if 'spread' in self.current_data.columns:
                idx = self._find_closest_index(timestamp)
                if idx is not None:
                    return self.current_data.iloc[idx]['spread']
            
            # Fallback a modelo dinámico
            return self.get_current_spread(timestamp)
        
        return 2.0  # Valor por defecto
    
    def get_current_slippage(self, timestamp: datetime, order_type: OrderType) -> float:
        """Obtener slippage actual basado en el modelo"""
        if self.config.slippage_model == "fixed":
            return self.config.max_slippage / 2  # Slippage fijo medio
            
        elif self.config.slippage_model == "volatility":
            idx = self._find_closest_index(timestamp)
            if idx is None:
                return self.slippage_model_params['base_slippage']
                
            # Calcular slippage basado en volatilidad
            current_vol = self.current_data.iloc[idx]['short_vol'] if 'short_vol' in self.current_data.columns else 0
            long_vol = self.current_data.iloc[idx]['long_vol'] if 'long_vol' in self.current_data.columns else 0
            
            if long_vol > 0:
                vol_ratio = current_vol / long_vol if long_vol > 0 else 1.0
                slippage = self.slippage_model_params['base_slippage'] * (1 + vol_ratio)
                return min(slippage, self.config.max_slippage)
            
            return self.slippage_model_params['base_slippage']
            
        elif self.config.slippage_model == "real":
            # Usar slippage real si está disponible
            return np.random.normal(0.5, 0.3)  # Media 0.5 pips, desv 0.3
        
        return 0.5  # Valor por defecto
    
    def _find_closest_index(self, timestamp: datetime) -> Optional[int]:
        """Encontrar índice más cercano a un timestamp"""
        if self.current_data is None:
            return None
            
        try:
            # Convertir índice a datetime si es necesario
            data_times = pd.to_datetime(self.current_data.index)
            target_time = pd.to_datetime(timestamp)
            
            # Encontrar el índice más cercano
            time_diffs = abs(data_times - target_time)
            closest_idx = time_diffs.idxmin()
            
            return self.current_data.index.get_loc(closest_idx)
        except:
            return None
    
    def calculate_margin_requirement(self, symbol: str, lots: float, price: float) -> float:
        """Calcular requerimiento de margen"""
        # Para Forex, típicamente 1 lote = 100,000 unidades
        contract_size = 100000  # Tamaño del contrato estándar
        margin_percent = 1.0 / self.config.leverage
        
        # Calcular margen en la divisa base
        margin_base = lots * contract_size * margin_percent
        
        # Convertir a USD (asumiendo cuenta en USD)
        # Para EURUSD, el margen ya está en USD
        margin_usd = margin_base * price
        
        return margin_usd
    
    def open_order(self, symbol: str, order_type: OrderType, lots: float, 
                   open_price: float, open_time: datetime, 
                   sl: Optional[float] = None, tp: Optional[float] = None,
                   magic_number: int = 0, comment: str = "") -> Optional[BacktestOrder]:
        """Abrir una nueva orden"""
        
        # Validar tamaño de lote
        if lots < self.config.min_lot_size or lots > self.config.max_lot_size:
            logger.error(f"Tamaño de lote inválido: {lots}")
            return None
        
        # Calcular spread y slippage
        current_spread = self.get_current_spread(open_time)
        current_slippage = self.get_current_slippage(open_time, order_type)
        
        # Ajustar precio de apertura por slippage
        slippage_pips = current_slippage
        if order_type in [OrderType.BUY, OrderType.BUY_LIMIT, OrderType.BUY_STOP]:
            adjusted_price = open_price + (slippage_pips * 0.0001)  # Sumar slippage para compras
        else:
            adjusted_price = open_price - (slippage_pips * 0.0001)  # Restar slippage para ventas
        
        # Calcular comisión
        commission = self.config.commission_per_lot * lots
        
        # Calcular requerimiento de margen
        margin_required = self.calculate_margin_requirement(symbol, lots, adjusted_price)
        
        # Verificar margen disponible
        if margin_required > self.free_margin:
            logger.error(f"Margen insuficiente. Requerido: ${margin_required:.2f}, Disponible: ${self.free_margin:.2f}")
            return None
        
        # Crear orden
        order = BacktestOrder(
            ticket=self.ticket_counter,
            symbol=symbol,
            order_type=order_type,
            lots=lots,
            open_price=adjusted_price,
            open_time=open_time,
            sl=sl,
            tp=tp,
            commission=commission,
            magic_number=magic_number,
            comment=comment,
            slippage=current_slippage,
            spread_at_open=current_spread
        )
        
        # Actualizar estado de la cuenta
        self.orders.append(order)
        self.balance -= commission  # Deducir comisión
        self.margin_used += margin_required
        self.free_margin = self.equity - self.margin_used
        self.ticket_counter += 1
        
        logger.info(f"Orden abierta: {order.ticket} | {order_type.value} {lots} {symbol} @ {adjusted_price:.5f}")
        
        return order
    
    def close_order(self, ticket: int, close_price: float, close_time: datetime, 
                   comment: str = "") -> bool:
        """Cerrar una orden existente"""
        
        # Encontrar la orden
        order = None
        for i, ord in enumerate(self.orders):
            if ord.ticket == ticket:
                order = ord
                del self.orders[i]
                break
        
        if order is None:
            logger.error(f"Orden no encontrada: {ticket}")
            return False
        
        # Calcular slippage de cierre
        close_slippage = self.get_current_slippage(close_time, order.order_type)
        
        # Ajustar precio de cierre por slippage
        if order.order_type in [OrderType.BUY, OrderType.BUY_LIMIT, OrderType.BUY_STOP]:
            adjusted_close_price = close_price - (close_slippage * 0.0001)  # Restar slippage para cierre de compras
        else:
            adjusted_close_price = close_price + (close_slippage * 0.0001)  # Sumar slippage para cierre de ventas
        
        # Calcular P&L
        if order.order_type in [OrderType.BUY, OrderType.BUY_LIMIT, OrderType.BUY_STOP]:
            pnl = (adjusted_close_price - order.open_price) * order.lots * 100000  # Pips * valor por pip
        else:
            pnl = (order.open_price - adjusted_close_price) * order.lots * 100000
        
        # Calcular swap (interés nocturno)
        swap = 0.0
        if self.config.swap_enabled:
            days_held = (close_time - order.open_time).days
            if days_held > 0:
                # Swap simplificado: -$5 por lote por noche (para EURUSD)
                swap = -5.0 * order.lots * days_held
        
        # Actualizar orden
        order.close_price = adjusted_close_price
        order.close_time = close_time
        order.profit = pnl
        order.swap = swap
        order.status = OrderStatus.CLOSED
        order.comment = f"{order.comment} | {comment}".strip()
        
        # Actualizar cuenta
        self.balance += pnl + swap
        self.margin_used -= self.calculate_margin_requirement(order.symbol, order.lots, order.open_price)
        self.equity = self.balance  # Simplificado, sin posiciones abiertas
        self.free_margin = self.equity - self.margin_used
        
        # Actualizar drawdown
        if self.balance > self.max_balance:
            self.max_balance = self.balance
        
        current_drawdown = (self.max_balance - self.balance) / self.max_balance * 100
        if current_drawdown > self.max_drawdown:
            self.max_drawdown = current_drawdown
        
        # Actualizar estadísticas
        self._update_statistics(order)
        
        # Guardar en historial
        self.history.append(order)
        
        logger.info(f"Orden cerrada: {ticket} | P&L: ${pnl:.2f} | Swap: ${swap:.2f}")
        
        return True
    
    def _update_statistics(self, order: BacktestOrder):
        """Actualizar estadísticas del backtesting"""
        self.stats['total_trades'] += 1
        self.stats['total_profit'] += order.profit
        self.stats['total_commission'] += order.commission
        self.stats['total_swap'] += order.swap
        
        # Calcular pips
        if order.order_type in [OrderType.BUY, OrderType.BUY_LIMIT, OrderType.BUY_STOP]:
            pips = (order.close_price - order.open_price) / 0.0001
        else:
            pips = (order.open_price - order.close_price) / 0.0001
        
        self.stats['total_pips'] += pips
        
        # Trade ganador/perdedor
        if order.profit > 0:
            self.stats['winning_trades'] += 1
            if order.profit > self.stats['largest_win']:
                self.stats['largest_win'] = order.profit
        else:
            self.stats['losing_trades'] += 1
            if order.profit < self.stats['largest_loss']:
                self.stats['largest_loss'] = order.profit
        
        # Actualizar promedios
        if self.stats['winning_trades'] > 0:
            self.stats['avg_win'] = (self.stats['total_profit'] + abs(self.stats['largest_loss'])) / self.stats['winning_trades']
        
        if self.stats['losing_trades'] > 0:
            self.stats['avg_loss'] = self.stats['largest_loss'] / self.stats['losing_trades']
        
        # Profit factor
        gross_profit = sum(o.profit for o in self.history if o.profit > 0)
        gross_loss = abs(sum(o.profit for o in self.history if o.profit < 0))
        
        if gross_loss > 0:
            self.stats['profit_factor'] = gross_profit / gross_loss
        
        # Win rate
        if self.stats['total_trades'] > 0:
            self.stats['win_rate'] = self.stats['winning_trades'] / self.stats['total_trades'] * 100
    
    def get_results(self) -> Dict[str, Any]:
        """Obtener resultados completos del backtesting"""
        if self.stats['total_trades'] == 0:
            return {"error": "No hay trades para analizar"}
        
        # Calcular métricas adicionales
        final_balance = self.balance
        total_return = (final_balance - self.config.initial_balance) / self.config.initial_balance * 100
        
        # Sharpe ratio (simplificado)
        returns = [o.profit for o in self.history]
        if len(returns) > 1:
            avg_return = np.mean(returns)
            std_return = np.std(returns)
            sharpe = (avg_return / std_return) * np.sqrt(252) if std_return > 0 else 0  # Anualizado
        else:
            sharpe = 0
        
        return {
            "summary": {
                "initial_balance": self.config.initial_balance,
                "final_balance": final_balance,
                "total_return_pct": total_return,
                "max_drawdown_pct": self.max_drawdown,
                "total_trades": self.stats['total_trades'],
                "winning_trades": self.stats['winning_trades'],
                "losing_trades": self.stats['losing_trades'],
                "win_rate_pct": self.stats.get('win_rate', 0),
                "profit_factor": self.stats['profit_factor'],
                "sharpe_ratio": sharpe
            },
            "details": {
                "total_profit": self.stats['total_profit'],
                "total_commission": self.stats['total_commission'],
                "total_swap": self.stats['total_swap'],
                "total_pips": self.stats['total_pips'],
                "largest_win": self.stats['largest_win'],
                "largest_loss": self.stats['largest_loss'],
                "avg_win": self.stats['avg_win'],
                "avg_loss": self.stats['avg_loss']
            },
            "orders": self.history,
            "config": self.config
        }
    
    def print_results(self):
        """Imprimir resultados del backtesting"""
        results = self.get_results()
        
        if "error" in results:
            print(f"❌ Error: {results['error']}")
            return
        
        summary = results['summary']
        details = results['details']
        
        print("\n" + "="*60)
        print("📊 RESULTADOS DEL BACKTESTING")
        print("="*60)
        
        print(f"💰 Balance Inicial:    ${summary['initial_balance']:,.2f}")
        print(f"💰 Balance Final:      ${summary['final_balance']:,.2f}")
        print(f"📈 Retorno Total:      {summary['total_return_pct']:.2f}%")
        print(f"📉 Drawdown Máximo:    {summary['max_drawdown_pct']:.2f}%")
        print()
        
        print(f"🎯 Total Trades:       {summary['total_trades']}")
        print(f"✅ Trades Ganadores:   {summary['winning_trades']} ({summary['win_rate_pct']:.1f}%)")
        print(f"❌ Trades Perdedores:  {summary['losing_trades']}")
        print(f"⚖️  Factor de Ganancia: {summary['profit_factor']:.2f}")
        print(f"📊 Ratio de Sharpe:    {summary['sharpe_ratio']:.2f}")
        print()
        
        print(f"💵 Ganancia Total:   ${details['total_profit']:,.2f}")
        print(f"💸 Comisiones:        ${details['total_commission']:,.2f}")
        print(f"🔄 Swaps:             ${details['total_swap']:,.2f}")
        print(f"📈 Total Pips:        {details['total_pips']:,.0f}")
        print()
        
        print(f"🏆 Mayor Ganancia:    ${details['largest_win']:,.2f}")
        print(f"💔 Mayor Pérdida:     ${details['largest_loss']:,.2f}")
        print(f"📊 Ganancia Promedio: ${details['avg_win']:,.2f}")
        print(f"📊 Pérdida Promedio:  ${details['avg_loss']:,.2f}")
        
        print("="*60)
        
        # Evaluación de desempeño
        if summary['total_return_pct'] > 0 and summary['max_drawdown_pct'] < 20:
            print("🚀 EXCELENTE: Estrategia muy rentable con bajo riesgo")
        elif summary['total_return_pct'] > 0 and summary['max_drawdown_pct'] < 40:
            print("✅ BUENO: Estrategia rentable con riesgo moderado")
        elif summary['total_return_pct'] > 0:
            print("⚠️  ACEPTABLE: Estrategia rentable pero con alto riesgo")
        else:
            print("❌ PÉSIMO: Estrategia no rentable")
        
        print("="*60)


# Funciones auxiliares para integración
def create_backtest_config(**kwargs) -> BacktestConfig:
    """Crear configuración de backtesting"""
    return BacktestConfig(**kwargs)

def run_strategy_backtest(strategy, data: pd.DataFrame, config: BacktestConfig = None) -> Dict[str, Any]:
    """Ejecutar backtesting de una estrategia"""
    engine = AdvancedBacktestEngine(config)
    engine.set_market_data(data)
    
    # Aquí iría la lógica para ejecutar la estrategia
    # Esto es un placeholder que debe ser implementado según la estrategia específica
    
    return engine.get_results()