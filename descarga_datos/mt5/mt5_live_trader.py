"""
Sistema de trading en vivo para MetaTrader 5 con gestión de errores y reconexión automática
"""

import asyncio
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional, Callable
import logging
import time
import threading
from dataclasses import dataclass
from enum import Enum
import queue
import MetaTrader5 as mt5

logger = logging.getLogger(__name__)

class ConnectionStatus(Enum):
    DISCONNECTED = "disconnected"
    CONNECTING = "connecting"
    CONNECTED = "connected"
    RECONNECTING = "reconnecting"
    ERROR = "error"

class OrderStatus(Enum):
    PENDING = "pending"
    OPEN = "open"
    CLOSED = "closed"
    CANCELLED = "cancelled"
    REJECTED = "rejected"

@dataclass
class LiveOrder:
    """Representa una orden en vivo"""
    ticket: int
    symbol: str
    order_type: str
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

class MT5LiveTrader:
    """Sistema de trading en vivo para MT5 con gestión robusta de errores"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.connection_status = ConnectionStatus.DISCONNECTED
        self.reconnect_attempts = 0
        self.max_reconnect_attempts = config.get('max_reconnect_attempts', 5)
        self.reconnect_delay = config.get('reconnect_delay', 5)  # segundos
        
        # Estado de trading
        self.is_trading = False
        self.trading_thread = None
        self.stop_trading = threading.Event()
        
        # Órdenes y posiciones
        self.open_orders: Dict[int, LiveOrder] = {}
        self.closed_orders: Dict[int, LiveOrder] = {}
        self.pending_orders: List[LiveOrder] = []
        
        # Colas de mensajes
        self.order_queue = queue.Queue()
        self.data_queue = queue.Queue()
        self.alert_queue = queue.Queue()
        
        # Callbacks
        self.on_order_executed: Optional[Callable] = None
        self.on_order_closed: Optional[Callable] = None
        self.on_connection_lost: Optional[Callable] = None
        self.on_error: Optional[Callable] = None
        
        # Monitoreo
        self.last_heartbeat = datetime.now()
        self.heartbeat_interval = config.get('heartbeat_interval', 30)  # segundos
        self.connection_monitor_thread = None
        self.data_monitor_thread = None
        
        # Estadísticas
        self.stats = {
            'total_trades': 0,
            'successful_trades': 0,
            'failed_trades': 0,
            'connection_drops': 0,
            'reconnections': 0,
            'last_trade_time': None,
            'uptime_start': datetime.now()
        }
        
        # Configuración de símbolos
        self.symbols = config.get('symbols', ['EURUSD'])
        self.timeframes = config.get('timeframes', [mt5.TIMEFRAME_H4])
        
        # Límites de trading
        self.max_daily_trades = config.get('max_daily_trades', 50)
        self.max_lot_size = config.get('max_lot_size', 10.0)
        self.min_lot_size = config.get('min_lot_size', 0.01)
        
        logger.info("MT5LiveTrader inicializado")
    
    def connect(self) -> bool:
        """Conectar a MT5 con manejo robusto de errores"""
        try:
            self.connection_status = ConnectionStatus.CONNECTING
            logger.info("Conectando a MT5...")
            
            # Inicializar MT5
            if not mt5.initialize():
                error_code, error_desc = mt5.last_error()
                logger.error(f"Error inicializando MT5: {error_code} - {error_desc}")
                self.connection_status = ConnectionStatus.ERROR
                return False
            
            # Login
            login = self.config.get('login')
            password = self.config.get('password')
            server = self.config.get('server')
            
            if not all([login, password, server]):
                logger.error("Credenciales de MT5 incompletas")
                self.connection_status = ConnectionStatus.ERROR
                return False
            
            authorized = mt5.login(login=login, password=password, server=server)
            if not authorized:
                error_code, error_desc = mt5.last_error()
                logger.error(f"Error en login MT5: {error_code} - {error_desc}")
                self.connection_status = ConnectionStatus.ERROR
                mt5.shutdown()
                return False
            
            # Verificar conexión
            account_info = mt5.account_info()
            if account_info is None:
                logger.error("No se pudo obtener información de la cuenta")
                self.connection_status = ConnectionStatus.ERROR
                mt5.shutdown()
                return False
            
            logger.info(f"Conectado exitosamente a MT5 - Cuenta: {account_info.login}")
            self.connection_status = ConnectionStatus.CONNECTED
            self.reconnect_attempts = 0
            self.stats['reconnections'] += 1
            
            # Iniciar monitoreo
            self._start_connection_monitor()
            
            return True
            
        except Exception as e:
            logger.error(f"Excepción conectando a MT5: {e}")
            self.connection_status = ConnectionStatus.ERROR
            return False
    
    def disconnect(self):
        """Desconectar de MT5 de forma segura"""
        try:
            logger.info("Desconectando de MT5...")
            self.stop_trading.set()
            self.connection_status = ConnectionStatus.DISCONNECTED
            
            # Detener monitoreo
            if self.connection_monitor_thread and self.connection_monitor_thread.is_alive():
                self.connection_monitor_thread.join(timeout=5)
            
            if self.data_monitor_thread and self.data_monitor_thread.is_alive():
                self.data_monitor_thread.join(timeout=5)
            
            # Cerrar MT5
            mt5.shutdown()
            logger.info("Desconectado de MT5")
            
        except Exception as e:
            logger.error(f"Error desconectando de MT5: {e}")
    
    def reconnect(self) -> bool:
        """Reconectar a MT5 con backoff exponencial"""
        if self.reconnect_attempts >= self.max_reconnect_attempts:
            logger.error("Máximo de intentos de reconexión alcanzado")
            return False
        
        self.connection_status = ConnectionStatus.RECONNECTING
        self.reconnect_attempts += 1
        self.stats['connection_drops'] += 1
        
        # Backoff exponencial
        delay = self.reconnect_delay * (2 ** (self.reconnect_attempts - 1))
        delay = min(delay, 300)  # Máximo 5 minutos
        
        logger.info(f"Reconectando en {delay} segundos (intento {self.reconnect_attempts}/{self.max_reconnect_attempts})")
        time.sleep(delay)
        
        # Intentar reconexión
        success = self.connect()
        
        if success:
            logger.info("Reconexión exitosa")
            self.reconnect_attempts = 0
            
            # Notificar callback
            if self.on_connection_lost:
                try:
                    self.on_connection_lost(reconnected=True)
                except Exception as e:
                    logger.error(f"Error en callback de reconexión: {e}")
        else:
            logger.warning(f"Reconexión fallida (intento {self.reconnect_attempts})")
        
        return success
    
    def _start_connection_monitor(self):
        """Iniciar monitoreo de conexión"""
        if self.connection_monitor_thread and self.connection_monitor_thread.is_alive():
            return
        
        self.connection_monitor_thread = threading.Thread(target=self._monitor_connection)
        self.connection_monitor_thread.daemon = True
        self.connection_monitor_thread.start()
        logger.info("Monitoreo de conexión iniciado")
    
    def _monitor_connection(self):
        """Monitorear estado de conexión"""
        while not self.stop_trading.is_set():
            try:
                # Verificar conexión cada intervalo
                if self.connection_status == ConnectionStatus.CONNECTED:
                    # Ping a MT5
                    if not mt5.terminal_info():
                        logger.warning("Conexión perdida detectada")
                        self.connection_status = ConnectionStatus.DISCONNECTED
                        self.reconnect()
                    
                    # Actualizar heartbeat
                    self.last_heartbeat = datetime.now()
                
                time.sleep(self.heartbeat_interval)
                
            except Exception as e:
                logger.error(f"Error en monitoreo de conexión: {e}")
                time.sleep(self.heartbeat_interval)
    
    def start_trading(self) -> bool:
        """Iniciar trading en vivo"""
        if not self.is_connected():
            logger.error("No conectado a MT5")
            return False
        
        if self.is_trading:
            logger.warning("Trading ya está activo")
            return True
        
        try:
            logger.info("Iniciando trading en vivo...")
            self.is_trading = True
            self.stop_trading.clear()
            
            # Iniciar thread de trading
            self.trading_thread = threading.Thread(target=self._trading_loop)
            self.trading_thread.daemon = True
            self.trading_thread.start()
            
            # Iniciar monitoreo de datos
            self._start_data_monitor()
            
            logger.info("Trading en vivo iniciado")
            return True
            
        except Exception as e:
            logger.error(f"Error iniciando trading: {e}")
            self.is_trading = False
            return False
    
    def stop_trading_safe(self):
        """Detener trading de forma segura"""
        try:
            logger.info("Deteniendo trading...")
            self.is_trading = False
            self.stop_trading.set()
            
            # Esperar a que termine el thread
            if self.trading_thread and self.trading_thread.is_alive():
                self.trading_thread.join(timeout=10)
            
            logger.info("Trading detenido")
            
        except Exception as e:
            logger.error(f"Error deteniendo trading: {e}")
    
    def _trading_loop(self):
        """Loop principal de trading"""
        logger.info("Loop de trading iniciado")
        
        while not self.stop_trading.is_set():
            try:
                if not self.is_connected():
                    time.sleep(1)
                    continue
                
                # Procesar órdenes pendientes
                self._process_pending_orders()
                
                # Actualizar estado de órdenes abiertas
                self._update_open_orders()
                
                # Ejecutar estrategia
                self._execute_strategy()
                
                # Pequeña pausa para no sobrecargar
                time.sleep(0.1)
                
            except Exception as e:
                logger.error(f"Error en loop de trading: {e}")
                if self.on_error:
                    try:
                        self.on_error(e)
                    except:
                        pass
                time.sleep(1)
        
        logger.info("Loop de trading terminado")
    
    def _start_data_monitor(self):
        """Iniciar monitoreo de datos"""
        if self.data_monitor_thread and self.data_monitor_thread.is_alive():
            return
        
        self.data_monitor_thread = threading.Thread(target=self._monitor_data)
        self.data_monitor_thread.daemon = True
        self.data_monitor_thread.start()
        logger.info("Monitoreo de datos iniciado")
    
    def _monitor_data(self):
        """Monitorear datos de mercado"""
        while not self.stop_trading.is_set():
            try:
                # Actualizar datos de símbolos
                for symbol in self.symbols:
                    self._update_symbol_data(symbol)
                
                time.sleep(1)  # Actualizar cada segundo
                
            except Exception as e:
                logger.error(f"Error en monitoreo de datos: {e}")
                time.sleep(5)
    
    def _update_symbol_data(self, symbol: str):
        """Actualizar datos de un símbolo"""
        try:
            # Obtener datos del símbolo
            symbol_info = mt5.symbol_info(symbol)
            if symbol_info is None:
                logger.warning(f"No se pudo obtener info del símbolo: {symbol}")
                return
            
            # Verificar si el mercado está abierto
            if not symbol_info.visible:
                logger.warning(f"Símbolo no visible: {symbol}")
                return
            
            # Obtener últimos datos
            rates = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_M1, 0, 10)
            if rates is None or len(rates) == 0:
                logger.warning(f"No se pudieron obtener datos para: {symbol}")
                return
            
            # Procesar datos
            latest_data = rates[-1]
            self.data_queue.put({
                'symbol': symbol,
                'timestamp': datetime.fromtimestamp(latest_data['time']),
                'bid': latest_data['close'],
                'ask': latest_data['close'] + symbol_info.spread * 0.00001,
                'spread': symbol_info.spread,
                'volume': latest_data['tick_volume']
            })
            
        except Exception as e:
            logger.error(f"Error actualizando datos de {symbol}: {e}")
    
    def _execute_strategy(self):
        """Ejecutar lógica de la estrategia (placeholder)"""
        # Esta función debe ser sobrescrita por la estrategia específica
        pass
    
    def is_connected(self) -> bool:
        """Verificar si está conectado a MT5"""
        return self.connection_status == ConnectionStatus.CONNECTED
    
    def is_trading_active(self) -> bool:
        """Verificar si el trading está activo"""
        return self.is_trading and self.is_connected()
    
    def get_account_info(self) -> Optional[Dict]:
        """Obtener información de la cuenta"""
        try:
            if not self.is_connected():
                return None
            
            account_info = mt5.account_info()
            if account_info is None:
                return None
            
            return {
                'login': account_info.login,
                'balance': account_info.balance,
                'equity': account_info.equity,
                'margin': account_info.margin,
                'free_margin': account_info.margin_free,
                'margin_level': account_info.margin_level,
                'leverage': account_info.leverage,
                'currency': account_info.currency,
                'name': account_info.name,
                'company': account_info.company,
                'server': account_info.server
            }
            
        except Exception as e:
            logger.error(f"Error obteniendo info de cuenta: {e}")
            return None
    
    def get_positions(self) -> List[Dict]:
        """Obtener posiciones abiertas"""
        try:
            if not self.is_connected():
                return []
            
            positions = mt5.positions_get()
            if positions is None:
                return []
            
            result = []
            for pos in positions:
                result.append({
                    'ticket': pos.ticket,
                    'symbol': pos.symbol,
                    'type': pos.type,
                    'lots': pos.volume,
                    'open_price': pos.price_open,
                    'current_price': pos.price_current,
                    'sl': pos.sl,
                    'tp': pos.tp,
                    'profit': pos.profit,
                    'swap': pos.swap,
                    'commission': pos.commission,
                    'magic': pos.magic,
                    'comment': pos.comment,
                    'time': datetime.fromtimestamp(pos.time)
                })
            
            return result
            
        except Exception as e:
            logger.error(f"Error obteniendo posiciones: {e}")
            return []
    
    def get_orders(self) -> List[Dict]:
        """Obtener órdenes pendientes"""
        try:
            if not self.is_connected():
                return []
            
            orders = mt5.orders_get()
            if orders is None:
                return []
            
            result = []
            for order in orders:
                result.append({
                    'ticket': order.ticket,
                    'symbol': order.symbol,
                    'type': order.type,
                    'lots': order.volume_current,
                    'price': order.price_open,
                    'sl': order.sl,
                    'tp': order.tp,
                    'magic': order.magic,
                    'comment': order.comment,
                    'time': datetime.fromtimestamp(order.time_setup)
                })
            
            return result
            
        except Exception as e:
            logger.error(f"Error obteniendo órdenes: {e}")
            return []
    
    def open_position(self, symbol: str, order_type: str, lots: float,
                     price: float = 0.0, sl: float = 0.0, tp: float = 0.0,
                     magic: int = 0, comment: str = "") -> Optional[int]:
        """Abrir una posición"""
        try:
            if not self.is_connected():
                logger.error("No conectado a MT5")
                return None
            
            # Validar parámetros
            if lots < self.min_lot_size or lots > self.max_lot_size:
                logger.error(f"Tamaño de lote inválido: {lots}")
                return None
            
            # Preparar orden
            symbol_info = mt5.symbol_info(symbol)
            if symbol_info is None:
                logger.error(f"Símbolo no encontrado: {symbol}")
                return None
            
            # Determinar tipo de orden
            if order_type.upper() == "BUY":
                order_type_mt5 = mt5.ORDER_TYPE_BUY
                price = symbol_info.ask if price == 0 else price
            elif order_type.upper() == "SELL":
                order_type_mt5 = mt5.ORDER_TYPE_SELL
                price = symbol_info.bid if price == 0 else price
            else:
                logger.error(f"Tipo de orden desconocido: {order_type}")
                return None
            
            # Crear request
            request = {
                "action": mt5.TRADE_ACTION_DEAL,
                "symbol": symbol,
                "volume": lots,
                "type": order_type_mt5,
                "price": price,
                "sl": sl,
                "tp": tp,
                "magic": magic,
                "comment": comment,
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": mt5.ORDER_FILLING_IOC,
            }
            
            # Enviar orden
            result = mt5.order_send(request)
            
            if result.retcode != mt5.TRADE_RETCODE_DONE:
                logger.error(f"Error abriendo posición: {result.retcode} - {result.comment}")
                return None
            
            logger.info(f"Posición abierta: {result.order} | {order_type} {lots} {symbol} @ {price:.5f}")
            
            # Actualizar estadísticas
            self.stats['total_trades'] += 1
            self.stats['successful_trades'] += 1
            self.stats['last_trade_time'] = datetime.now()
            
            return result.order
            
        except Exception as e:
            logger.error(f"Excepción abriendo posición: {e}")
            self.stats['failed_trades'] += 1
            return None
    
    def close_position(self, ticket: int, lots: float = None, 
                      comment: str = "") -> bool:
        """Cerrar una posición"""
        try:
            if not self.is_connected():
                logger.error("No conectado a MT5")
                return False
            
            # Obtener posición
            position = mt5.positions_get(ticket=ticket)
            if position is None or len(position) == 0:
                logger.error(f"Posición no encontrada: {ticket}")
                return False
            
            pos = position[0]
            
            # Determinar tipo de cierre
            if pos.type == mt5.POSITION_TYPE_BUY:
                close_type = mt5.ORDER_TYPE_SELL
                price = mt5.symbol_info_tick(pos.symbol).bid
            else:
                close_type = mt5.ORDER_TYPE_BUY
                price = mt5.symbol_info_tick(pos.symbol).ask
            
            # Determinar volumen a cerrar
            volume = lots if lots is not None else pos.volume
            
            # Crear request
            request = {
                "action": mt5.TRADE_ACTION_DEAL,
                "symbol": pos.symbol,
                "volume": volume,
                "type": close_type,
                "position": ticket,
                "price": price,
                "comment": comment,
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": mt5.ORDER_FILLING_IOC,
            }
            
            # Enviar orden
            result = mt5.order_send(request)
            
            if result.retcode != mt5.TRADE_RETCODE_DONE:
                logger.error(f"Error cerrando posición: {result.retcode} - {result.comment}")
                return False
            
            logger.info(f"Posición cerrada: {ticket} | {volume} lotes @ {price:.5f}")
            return True
            
        except Exception as e:
            logger.error(f"Excepción cerrando posición: {e}")
            return False
    
    def modify_position(self, ticket: int, sl: float = None, tp: float = None) -> bool:
        """Modificar stop loss y take profit de una posición"""
        try:
            if not self.is_connected():
                logger.error("No conectado a MT5")
                return False
            
            # Obtener posición
            position = mt5.positions_get(ticket=ticket)
            if position is None or len(position) == 0:
                logger.error(f"Posición no encontrada: {ticket}")
                return False
            
            pos = position[0]
            
            # Preparar request
            request = {
                "action": mt5.TRADE_ACTION_SLTP,
                "symbol": pos.symbol,
                "position": ticket,
                "sl": sl if sl is not None else pos.sl,
                "tp": tp if tp is not None else pos.tp,
            }
            
            # Enviar orden
            result = mt5.order_send(request)
            
            if result.retcode != mt5.TRADE_RETCODE_DONE:
                logger.error(f"Error modificando posición: {result.retcode} - {result.comment}")
                return False
            
            logger.info(f"Posición modificada: {ticket} | SL: {sl} | TP: {tp}")
            return True
            
        except Exception as e:
            logger.error(f"Excepción modificando posición: {e}")
            return False
    
    def get_stats(self) -> Dict[str, Any]:
        """Obtener estadísticas del trader"""
        uptime = datetime.now() - self.stats['uptime_start']
        
        return {
            'connection_status': self.connection_status.value,
            'trading_active': self.is_trading_active(),
            'uptime_hours': uptime.total_seconds() / 3600,
            'total_trades': self.stats['total_trades'],
            'successful_trades': self.stats['successful_trades'],
            'failed_trades': self.stats['failed_trades'],
            'success_rate': (self.stats['successful_trades'] / self.stats['total_trades'] * 100) if self.stats['total_trades'] > 0 else 0,
            'connection_drops': self.stats['connection_drops'],
            'reconnections': self.stats['reconnections'],
            'last_trade_time': self.stats['last_trade_time'],
            'last_heartbeat': self.last_heartbeat,
            'open_positions': len(self.get_positions()),
            'pending_orders': len(self.get_orders())
        }
    
    def print_status(self):
        """Imprimir estado actual"""
        stats = self.get_stats()
        
        print("\n" + "="*60)
        print("📊 ESTADO DEL TRADER MT5")
        print("="*60)
        print(f"🔗 Estado de Conexión: {stats['connection_status']}")
        print(f"💰 Trading Activo: {'✅' if stats['trading_active'] else '❌'}")
        print(f"⏰ Tiempo Activo: {stats['uptime_hours']:.1f} horas")
        print()
        print(f"🎯 Total Trades: {stats['total_trades']}")
        print(f"✅ Exitosos: {stats['successful_trades']} ({stats['success_rate']:.1f}%)")
        print(f"❌ Fallidos: {stats['failed_trades']}")
        print()
        print(f"🔌 Caídas de Conexión: {stats['connection_drops']}")
        print(f"🔄 Reconexiones: {stats['reconnections']}")
        print(f"📊 Posiciones Abiertas: {stats['open_positions']}")
        print(f"⏳ Órdenes Pendientes: {stats['pending_orders']}")
        
        if stats['last_trade_time']:
            print(f"🕐 Último Trade: {stats['last_trade_time'].strftime('%Y-%m-%d %H:%M:%S')}")
        
        print("="*60)


# Funciones auxiliares
def create_mt5_trader(config: Dict[str, Any]) -> MT5LiveTrader:
    """Crear instancia de MT5LiveTrader"""
    return MT5LiveTrader(config)

def test_mt5_connection(config: Dict[str, Any]) -> bool:
    """Probar conexión a MT5"""
    trader = MT5LiveTrader(config)
    success = trader.connect()
    
    if success:
        account_info = trader.get_account_info()
        if account_info:
            print(f"✅ Conexión exitosa - Cuenta: {account_info['login']}")
            print(f"💰 Balance: ${account_info['balance']:,.2f}")
            print(f"📈 Equity: ${account_info['equity']:,.2f}")
        
        trader.disconnect()
        return True
    else:
        print("❌ Falló la conexión a MT5")
        return False