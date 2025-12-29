import os
import time
import logging
from typing import Optional, Dict, Any, List, Tuple
from datetime import datetime, timedelta
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

# Manejo robusto de importación de MT5
try:
    import metatrader5 as mt5
    MT5_AVAILABLE = True
    
    # Verificar que el módulo tenga los atributos necesarios
    if not hasattr(mt5, 'account_info'):
        logger.warning("metatrader5 instalado pero incompleto. Creando mock.")
        MT5_AVAILABLE = False
        
except ImportError:
    MT5_AVAILABLE = False
    logger.warning("metatrader5 no está instalado. Usando modo simulación.")

# Crear mock de MT5 si no está disponible
if not MT5_AVAILABLE:
    class MT5Mock:
        def __getattr__(self, name):
            def mock_function(*args, **kwargs):
                logger.debug(f"MT5 Mock: Llamada a {name} con args={args}, kwargs={kwargs}")
                if name == 'account_info':
                    return lambda: type('AccountInfo', (), {
                        'login': 12345678,
                        'balance': 10000.0,
                        'equity': 10000.0,
                        'profit': 0.0,
                        'margin': 0.0,
                        'margin_free': 10000.0,
                        'leverage': 100,
                        'currency': 'USD',
                        'name': 'Demo Account'
                    })()
                elif name == 'initialize':
                    return lambda: True
                elif name == 'login':
                    return lambda *args, **kwargs: True
                elif name == 'shutdown':
                    return lambda: True
                elif name == 'last_error':
                    return lambda: (0, 'OK')
                elif name == 'positions_get':
                    return lambda **kwargs: []
                elif name == 'symbol_info_tick':
                    return lambda symbol: type('Tick', (), {
                        'ask': 1.0500,
                        'bid': 1.0498,
                        'time': int(time.time())
                    })()
                elif name == 'copy_rates_from_pos':
                    return lambda *args, **kwargs: None
                elif name == 'TIMEFRAME_H1':
                    return 16385
                elif name == 'TIMEFRAME_H4':
                    return 16386
                elif name == 'TIMEFRAME_D1':
                    return 16408
                else:
                    return lambda *args, **kwargs: None
            return mock_function
    
    mt5 = MT5Mock()

class MT5Connection:
    """
    Módulo de conexión robusto con MetaTrader 5
    Maneja conexiones seguras, reintentos automáticos y sincronización de datos
    """
    
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        self.login = int(os.getenv("MT5_LOGIN", getattr(self.config, "login", 0)))
        self.password = os.getenv("MT5_PASSWORD", getattr(self.config, "password", ""))
        self.server = os.getenv("MT5_SERVER", getattr(self.config, "server", ""))
        
        # Configuración de reintentos
        self.max_retries = getattr(self.config, "max_retries", 3)
        self.retry_delay = getattr(self.config, "retry_delay", 5)
        self.connection_timeout = getattr(self.config, "connection_timeout", 30)
        
        # Estado de conexión
        self.is_connected = False
        self.last_connection_time = None
        self.account_info = None
        
        # Símbolos disponibles
        self.available_symbols = []
        
        logger.info(f"MT5Connection inicializado - Servidor: {self.server}")
    
    def connect(self) -> bool:
      """
      Establece conexión segura con MT5 con sistema de reintentos (non-recursive)
      """
      # Si MT5 no está disponible, simular conexión para desarrollo
      if not MT5_AVAILABLE:
          logger.warning("MT5 no disponible - usando modo simulación para desarrollo")
          self.is_connected = True
          self.account_info = type('AccountInfo', (), {
              'login': 12345678,
              'balance': 10000.0,
              'equity': 10000.0,
              'profit': 0.0,
              'margin': 0.0,
              'margin_free': 10000.0,
              'leverage': 100
          })()
          self.last_connection_time = datetime.now()
          logger.info("✅ MT5 simulado conectado exitosamente (modo desarrollo)")
          return True
      
      connected = False
      for attempt in range(self.max_retries):
          try:
              logger.info(f"Intentando conexión MT5 (intento {attempt + 1}/{self.max_retries})")
              
              # Inicializar MT5 (non-recursive)
              if not mt5.initialize():
                  error_code, error_desc = mt5.last_error()
                  logger.error(f"Error al inicializar MT5: {error_code} - {error_desc}")
                  if attempt < self.max_retries - 1:
                      time.sleep(self.retry_delay)
                      continue
                  break
              
              # Login (non-recursive)
              if not mt5.login(self.login, password=self.password, server=self.server):
                  error_code, error_desc = mt5.last_error()
                  logger.error(f"Error en login MT5: {error_code} - {error_desc}")
                  if attempt < self.max_retries - 1:
                      time.sleep(self.retry_delay)
                      continue
                  break
              
              connected = True
              break
          except Exception as e:
              logger.error(f"Error en intento {attempt + 1}: {e}")
              if attempt < self.max_retries - 1:
                  time.sleep(self.retry_delay)
      
      if connected:
          self.is_connected = True
          self.account_info = mt5.account_info()
          self.last_connection_time = datetime.now()
          # Cargar símbolos disponibles
          self._load_available_symbols()
          logger.info("✅ MT5 conectado exitosamente")
          return True
      else:
          logger.error("❌ No se pudo conectar a MT5 después de múltiples intentos")
          return False
    
    def disconnect(self):
        """
        Cierra la conexión MT5 de forma segura
        """
        try:
            if self.is_connected:
                mt5.shutdown()
                self.is_connected = False
                logger.info("Conexión MT5 cerrada correctamente")
        except Exception as e:
            logger.error(f"Error al cerrar conexión MT5: {e}")
    
    def _load_available_symbols(self):
        """
        Carga la lista de símbolos disponibles en el servidor
        """
        try:
            symbols = mt5.symbols_get()
            if symbols:
                self.available_symbols = [symbol.name for symbol in symbols]
                logger.info(f"Símbolos disponibles cargados: {len(self.available_symbols)}")
            else:
                logger.warning("No se pudieron cargar símbolos disponibles")
        except Exception as e:
            logger.error(f"Error al cargar símbolos: {e}")
    
    def get_account_info(self) -> Optional[Dict[str, Any]]:
        """
        Obtiene información actualizada de la cuenta
        """
        try:
            if not self.is_connected:
                if not self.connect():
                    return None
            
            # Si MT5 no está disponible, devolver info simulada
            if not MT5_AVAILABLE:
                return {
                    'login': 12345678,
                    'balance': 10000.0,
                    'equity': 10000.0,
                    'margin': 0.0,
                    'free_margin': 10000.0,
                    'leverage': 100,
                    'profit': 0.0,
                    'currency': 'USD'
                }
            
            account_info = mt5.account_info()
            if account_info:
                return {
                    'login': account_info.login,
                    'balance': account_info.balance,
                    'equity': account_info.equity,
                    'margin': account_info.margin,
                    'free_margin': account_info.margin_free,
                    'leverage': account_info.leverage,
                    'profit': account_info.profit,
                    'currency': account_info.currency
                }
            return None
        except Exception as e:
            logger.error(f"Error al obtener información de cuenta: {e}")
            return None
    
    def get_historical_data(self, symbol: str, timeframe: int, start_date: datetime, 
                           end_date: datetime = None, max_bars: int = 100000) -> Optional[pd.DataFrame]:
        """
        Descarga datos históricos de MT5 con manejo de errores
        
        Args:
            symbol: Símbolo a descargar (ej: "EURUSD")
            timeframe: Timeframe MT5 (ej: mt5.TIMEFRAME_H1)
            start_date: Fecha de inicio
            end_date: Fecha final (opcional, default: ahora)
            max_bars: Máximo número de barras a descargar
        
        Returns:
            DataFrame con datos OHLCV o None si hay error
        """
        try:
            if not self.is_connected:
                if not self.connect():
                    return None
            
            end_date = end_date or datetime.now()
            
            logger.info(f"Descargando datos históricos: {symbol} {self._timeframe_to_string(timeframe)} "
                       f"desde {start_date} hasta {end_date}")
            
            # Descargar datos
            rates = mt5.copy_rates_range(symbol, timeframe, start_date, end_date)
            
            if rates is None or len(rates) == 0:
                logger.warning(f"No se pudieron obtener datos para {symbol}")
                return None
            
            # Convertir a DataFrame
            df = pd.DataFrame(rates)
            df['time'] = pd.to_datetime(df['time'], unit='s')
            df = df.rename(columns={
                'time': 'timestamp',
                'open': 'open',
                'high': 'high', 
                'low': 'low',
                'close': 'close',
                'tick_volume': 'volume'
            })
            
            # Limitar número de barras si es necesario
            if len(df) > max_bars:
                df = df.tail(max_bars)
                logger.info(f"Datos limitados a {max_bars} barras")
            
            logger.info(f"✅ Datos descargados: {len(df)} registros")
            return df
            
        except Exception as e:
            logger.error(f"Error al descargar datos históricos: {e}")
            return None
    
    def get_current_price(self, symbol: str) -> Optional[Dict[str, float]]:
        """
        Obtiene precio actual del símbolo
        """
        try:
            if not self.is_connected:
                if not self.connect():
                    return None
            
            tick = mt5.symbol_info_tick(symbol)
            if tick:
                return {
                    'bid': tick.bid,
                    'ask': tick.ask,
                    'last': tick.last,
                    'volume': tick.volume,
                    'time': tick.time
                }
            return None
        except Exception as e:
            logger.error(f"Error al obtener precio actual de {symbol}: {e}")
            return None
    
    def get_symbol_info(self, symbol: str) -> Optional[Dict[str, Any]]:
        """
        Obtiene información detallada del símbolo
        """
        try:
            if not self.is_connected:
                if not self.connect():
                    return None
            
            symbol_info = mt5.symbol_info(symbol)
            if symbol_info:
                return {
                    'name': symbol_info.name,
                    'description': symbol_info.description,
                    'point': symbol_info.point,
                    'digits': symbol_info.digits,
                    'spread': symbol_info.spread,
                    'volume_min': symbol_info.volume_min,
                    'volume_max': symbol_info.volume_max,
                    'volume_step': symbol_info.volume_step,
                    'contract_size': symbol_info.trade_contract_size,
                    'swap_long': symbol_info.swap_long,
                    'swap_short': symbol_info.swap_short
                }
            return None
        except Exception as e:
            logger.error(f"Error al obtener información de símbolo {symbol}: {e}")
            return None
    
    def place_order(self, symbol: str, order_type: int, volume: float, 
                   price: float = 0.0, sl: float = 0.0, tp: float = 0.0, 
                   comment: str = "", magic: int = 0) -> Optional[Dict[str, Any]]:
        """
        Coloca una orden en MT5 con validación de parámetros
        """
        try:
            if not self.is_connected:
                if not self.connect():
                    return None
            
            # Preparar orden
            request = {
                "action": mt5.TRADE_ACTION_DEAL,
                "symbol": symbol,
                "volume": volume,
                "type": order_type,
                "price": price,
                "sl": sl,
                "tp": tp,
                "deviation": 20,
                "magic": magic,
                "comment": comment,
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": mt5.ORDER_FILLING_IOC,
            }
            
            # Enviar orden
            result = mt5.order_send(request)
            
            if result.retcode != mt5.TRADE_RETCODE_DONE:
                logger.error(f"Error al enviar orden: {result.retcode} - {result.comment}")
                return None
            
            logger.info(f"✅ Orden ejecutada: {symbol} {self._order_type_to_string(order_type)} "
                       f"{volume} lotes a {price}")
            
            return {
                'ticket': result.order,
                'price': result.price,
                'volume': result.volume,
                'retcode': result.retcode,
                'comment': result.comment
            }
            
        except Exception as e:
            logger.error(f"Error al colocar orden: {e}")
            return None
    
    def get_positions(self, symbol: str = None) -> List[Dict[str, Any]]:
        """
        Obtiene posiciones abiertas
        """
        try:
            if not self.is_connected:
                if not self.connect():
                    return []
            
            positions = mt5.positions_get(symbol=symbol) if symbol else mt5.positions_get()
            
            if positions is None:
                return []
            
            result = []
            for pos in positions:
                result.append({
                    'ticket': pos.ticket,
                    'symbol': pos.symbol,
                    'type': pos.type,
                    'volume': pos.volume,
                    'price_open': pos.price_open,
                    'price_current': pos.price_current,
                    'sl': pos.sl,
                    'tp': pos.tp,
                    'profit': pos.profit,
                    'comment': pos.comment
                })
            
            return result
            
        except Exception as e:
            logger.error(f"Error al obtener posiciones: {e}")
            return []
    
    def close_position(self, ticket: int, deviation: int = 20) -> bool:
        """
        Cierra una posición por ticket
        """
        try:
            if not self.is_connected:
                if not self.connect():
                    return False
            
            position = mt5.positions_get(ticket=ticket)
            if not position:
                logger.error(f"Posición {ticket} no encontrada")
                return False
            
            position = position[0]
            
            # Preparar orden de cierre
            request = {
                "action": mt5.TRADE_ACTION_DEAL,
                "symbol": position.symbol,
                "volume": position.volume,
                "type": mt5.ORDER_TYPE_SELL if position.type == mt5.ORDER_TYPE_BUY else mt5.ORDER_TYPE_BUY,
                "position": ticket,
                "price": mt5.symbol_info_tick(position.symbol).bid if position.type == mt5.ORDER_TYPE_BUY else mt5.symbol_info_tick(position.symbol).ask,
                "deviation": deviation,
                "magic": 0,
                "comment": "Cierre automático",
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": mt5.ORDER_FILLING_IOC,
            }
            
            result = mt5.order_send(request)
            
            if result.retcode != mt5.TRADE_RETCODE_DONE:
                logger.error(f"Error al cerrar posición: {result.retcode} - {result.comment}")
                return False
            
            logger.info(f"✅ Posición {ticket} cerrada exitosamente")
            return True
            
        except Exception as e:
            logger.error(f"Error al cerrar posición {ticket}: {e}")
            return False
    
    def _timeframe_to_string(self, timeframe: int) -> str:
        """Convierte timeframe MT5 a string"""
        timeframe_map = {
            mt5.TIMEFRAME_M1: "M1",
            mt5.TIMEFRAME_M5: "M5", 
            mt5.TIMEFRAME_M15: "M15",
            mt5.TIMEFRAME_M30: "M30",
            mt5.TIMEFRAME_H1: "H1",
            mt5.TIMEFRAME_H4: "H4",
            mt5.TIMEFRAME_D1: "D1",
            mt5.TIMEFRAME_W1: "W1",
            mt5.TIMEFRAME_MN1: "MN1"
        }
        return timeframe_map.get(timeframe, f"TF_{timeframe}")
    
    def _order_type_to_string(self, order_type: int) -> str:
        """Convierte tipo de orden a string"""
        if order_type == mt5.ORDER_TYPE_BUY:
            return "BUY"
        elif order_type == mt5.ORDER_TYPE_SELL:
            return "SELL"
        else:
            return f"ORDER_{order_type}"
    
    def health_check(self) -> Dict[str, Any]:
        """
        Verifica el estado de la conexión
        """
        try:
            if not self.is_connected:
                return {'status': 'disconnected', 'error': 'No conectado'}
            
            # Verificar conexión activa
            account_info = self.get_account_info()
            if account_info is None:
                return {'status': 'error', 'error': 'No se pudo obtener información de cuenta'}
            
            return {
                'status': 'connected',
                'account_info': account_info,
                'last_connection': self.last_connection_time.isoformat() if self.last_connection_time else None,
                'symbols_loaded': len(self.available_symbols)
            }
            
        except Exception as e:
            return {'status': 'error', 'error': str(e)}
    
    def modify_position_sl_tp(self, ticket: int, sl: float = None, tp: float = None) -> bool:
        """
        Modifica el stop loss y/o take profit de una posición abierta
        
        Args:
            ticket: Ticket de la posición
            sl: Nuevo stop loss (opcional)
            tp: Nuevo take profit (opcional)
            
        Returns:
            True si la modificación fue exitosa, False en caso contrario
        """
        try:
            if not self.is_connected:
                if not self.connect():
                    return False
            
            # Obtener información de la posición
            position = mt5.positions_get(ticket=ticket)
            if not position:
                logger.error(f"No se encontró la posición con ticket {ticket}")
                return False
            
            position = position[0]
            
            # Preparar solicitud de modificación
            request = {
                "action": mt5.TRADE_ACTION_SLTP,
                "position": ticket,
                "sl": sl if sl is not None else position.sl,
                "tp": tp if tp is not None else position.tp,
                "symbol": position.symbol,
                "type": position.type,
                "volume": position.volume,
                "price": position.price_current,
            }
            
            # Enviar solicitud
            result = mt5.order_send(request)
            
            if result.retcode != mt5.TRADE_RETCODE_DONE:
                logger.error(f"Error al modificar posición {ticket}: {result.retcode} - {result.comment}")
                return False
            
            logger.info(f"✅ Posición {ticket} modificada: SL={sl}, TP={tp}")
            return True
            
        except Exception as e:
            logger.error(f"Error al modificar posición {ticket}: {e}")
            return False
    
    def apply_trailing_stop(self, ticket: int, trailing_distance: float, current_price: float = None) -> bool:
        """
        Aplica trailing stop a una posición
        
        Args:
            ticket: Ticket de la posición
            trailing_distance: Distancia del trailing stop en puntos
            current_price: Precio actual (opcional, se obtiene automáticamente si no se proporciona)
            
        Returns:
            True si el trailing stop fue aplicado exitosamente, False en caso contrario
        """
        try:
            if not self.is_connected:
                if not self.connect():
                    return False
            
            # Obtener información de la posición
            position = mt5.positions_get(ticket=ticket)
            if not position:
                logger.error(f"No se encontró la posición con ticket {ticket}")
                return False
            
            position = position[0]
            
            # Obtener precio actual si no se proporciona
            if current_price is None:
                symbol_info = self.get_current_price(position.symbol)
                if symbol_info:
                    current_price = symbol_info['bid'] if position.type == mt5.ORDER_TYPE_BUY else symbol_info['ask']
                else:
                    logger.error(f"No se pudo obtener el precio actual para {position.symbol}")
                    return False
            
            # Calcular nuevo stop loss basado en trailing distance
            if position.type == mt5.ORDER_TYPE_BUY:  # Posición larga
                new_sl = current_price - trailing_distance
                # Solo mover SL si es mejor que el actual (más alto)
                if new_sl > position.sl:
                    return self.modify_position_sl_tp(ticket, sl=new_sl)
                else:
                    logger.debug(f"Trailing stop no necesario para posición larga {ticket}: SL actual {position.sl} >= nuevo SL {new_sl}")
                    return True
            else:  # Posición corta
                new_sl = current_price + trailing_distance
                # Solo mover SL si es mejor que el actual (más bajo)
                if new_sl < position.sl:
                    return self.modify_position_sl_tp(ticket, sl=new_sl)
                else:
                    logger.debug(f"Trailing stop no necesario para posición corta {ticket}: SL actual {position.sl} <= nuevo SL {new_sl}")
                    return True
                    
        except Exception as e:
            logger.error(f"Error al aplicar trailing stop a posición {ticket}: {e}")
            return False
    
    def execute_scaled_take_profit(self, ticket: int, tp_levels: List[Dict], current_price: float = None) -> Dict[str, Any]:
        """
        Ejecuta take profit escalonado para una posición
        
        Args:
            ticket: Ticket de la posición
            tp_levels: Lista de niveles de take profit con formato:
                      [{'level': 1, 'price': 1.2345, 'percentage': 0.3, 'status': 'pending'}, ...]
            current_price: Precio actual (opcional)
            
        Returns:
            Dict con resultados de la ejecución:
            {
                'executed_levels': [],  # Niveles ejecutados
                'remaining_position': 0.0,  # Volumen restante
                'total_profit': 0.0,  # Ganancia total
                'status': 'partial'/'complete'/'none'
            }
        """
        try:
            if not self.is_connected:
                if not self.connect():
                    return {'error': 'No conectado a MT5'}
            
            # Obtener información de la posición
            position = mt5.positions_get(ticket=ticket)
            if not position:
                return {'error': f'No se encontró la posición con ticket {ticket}'}
            
            position = position[0]
            
            # Obtener precio actual si no se proporciona
            if current_price is None:
                symbol_info = self.get_current_price(position.symbol)
                if symbol_info:
                    current_price = symbol_info['bid'] if position.type == mt5.ORDER_TYPE_BUY else symbol_info['ask']
                else:
                    return {'error': f'No se pudo obtener el precio actual para {position.symbol}'}
            
            result = {
                'executed_levels': [],
                'remaining_position': position.volume,
                'total_profit': 0.0,
                'status': 'none'
            }
            
            total_executed_volume = 0.0
            total_profit = 0.0
            
            # Verificar cada nivel de take profit
            for tp_level in tp_levels:
                if tp_level['status'] != 'pending':
                    continue
                
                tp_price = tp_level['price']
                percentage = tp_level['percentage']
                volume_to_close = position.volume * percentage
                
                # Verificar si el nivel fue alcanzado
                should_execute = False
                if position.type == mt5.ORDER_TYPE_BUY:  # Posición larga
                    if current_price >= tp_price:
                        should_execute = True
                else:  # Posición corta
                    if current_price <= tp_price:
                        should_execute = True
                
                if should_execute:
                    # Cerrar el porcentaje correspondiente de la posición
                    close_result = self.close_position(ticket, volume_to_close)
                    
                    if close_result:
                        # Calcular profit de este nivel
                        profit = (tp_price - position.price_open) * volume_to_close * (1 if position.type == mt5.ORDER_TYPE_BUY else -1)
                        total_profit += profit
                        total_executed_volume += volume_to_close
                        
                        # Actualizar estado del nivel
                        tp_level['status'] = 'hit'
                        tp_level['hit_time'] = datetime.now().isoformat()
                        tp_level['actual_price'] = current_price
                        tp_level['executed_volume'] = volume_to_close
                        tp_level['profit'] = profit
                        
                        result['executed_levels'].append(tp_level.copy())
                        
                        logger.info(f"✅ Take profit nivel {tp_level['level']} ejecutado: "
                                  f"{volume_to_close} lotes @ {tp_price}, profit: ${profit:.2f}")
                    else:
                        logger.error(f"❌ Error al ejecutar take profit nivel {tp_level['level']}")
            
            # Actualizar resultados
            result['remaining_position'] = position.volume - total_executed_volume
            result['total_profit'] = total_profit
            
            if len(result['executed_levels']) == 0:
                result['status'] = 'none'
            elif result['remaining_position'] > 0:
                result['status'] = 'partial'
            else:
                result['status'] = 'complete'
            
            return result
            
        except Exception as e:
            logger.error(f"Error al ejecutar take profit escalonado: {e}")
            return {'error': str(e)}



# Ejemplo de uso
if __name__ == "__main__":
    # Configuración
    config = {
        "max_retries": 3,
        "retry_delay": 5,
        "connection_timeout": 30
    }
    
    # Crear conexión
    mt5_conn = MT5Connection(config)
    
    # Conectar
    if mt5_conn.connect():
        # Obtener información de cuenta
        account_info = mt5_conn.get_account_info()
        print(f"Cuenta conectada: {account_info}")
        
        # Obtener datos históricos
        from datetime import datetime, timedelta
        start_date = datetime.now() - timedelta(days=7)
        df = mt5_conn.get_historical_data("EURUSD", mt5.TIMEFRAME_H1, start_date)
        
        if df is not None:
            print(f"Datos descargados: {len(df)} registros")
            print(df.head())
        
        # Desconectar
        mt5_conn.disconnect()
    else:
        print("No se pudo conectar a MT5")