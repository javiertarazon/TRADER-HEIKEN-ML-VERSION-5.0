"""
Conexión real con MetaTrader 5 para extracción de datos históricos
Utiliza exclusivamente datos reales descargados directamente desde MT5
"""

import os
import time
import logging
from typing import Optional, Dict, Any, List, Tuple
from datetime import datetime, timedelta
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

# Importar MT5 si está disponible (opcional)
try:
    import MetaTrader5 as mt5
    MT5_AVAILABLE = True
except ImportError:
    mt5 = None
    MT5_AVAILABLE = False

class MT5RealConnection:
    """
    Conexión real con MetaTrader 5 para datos históricos auténticos
    """
    
    def __init__(self, config: Dict[str, Any] = None):
        if not MT5_AVAILABLE:
            logger.warning("MetaTrader5 no disponible - algunos métodos no funcionarán")
        
        self.config = config or {}
        
        # Credenciales MT5 desde variables de entorno o config
        self.login = int(os.getenv("MT5_LOGIN", getattr(self.config, "login", 0)))
        self.password = os.getenv("MT5_PASSWORD", getattr(self.config, "password", ""))
        self.server = os.getenv("MT5_SERVER", getattr(self.config, "server", ""))
        
        # Configuración de conexión
        self.max_retries = getattr(self.config, "max_retries", 3)
        self.retry_delay = getattr(self.config, "retry_delay", 5)
        self.connection_timeout = getattr(self.config, "connection_timeout", 30)
        
        # Estado de conexión
        self.is_connected = False
        self.last_connection_time = None
        self.account_info = None
        
        # Símbolos disponibles
        self.available_symbols = []
        
        # Ruta del terminal MT5
        self.mt5_path = os.getenv("MT5_PATH", r"C:\Program Files\MetaTrader 5\terminal64.exe")
        
        logger.info(f"MT5RealConnection inicializado - Servidor: {self.server}")
    
    def connect(self) -> bool:
        """
        Conectar a MT5 con reintentos
        """
        if not MT5_AVAILABLE:
            logger.error("MetaTrader5 no disponible en este sistema")
            return False
        
        if not self.login or not self.password or not self.server:
            logger.error("Credenciales MT5 incompletas. Verifique MT5_LOGIN, MT5_PASSWORD y MT5_SERVER")
            return False
            
        try:
            # Inicializar MT5 con ruta específica y credenciales
            logger.info(f"Iniciando MT5 desde: {self.mt5_path}")
            if not mt5.initialize(path=self.mt5_path, login=int(self.login), password=self.password, server=self.server):
                error_code, error_desc = mt5.last_error()
                logger.error(f"Error inicializando MT5: {error_code} - {error_desc}")
                return False
                
            logger.info(f"MT5 inicializado correctamente")
            
            for attempt in range(self.max_retries):
                logger.info(f"Intentando conexión MT5 - Intento {attempt + 1}/{self.max_retries}")
                logger.info(f"Login: {self.login}, Servidor: {self.server}")
                
                connected = mt5.login(
                    login=int(self.login),
                    password=self.password,
                    server=self.server
                )
                
                if connected:
                    self.is_connected = True
                    self.last_connection_time = datetime.now()
                    
                    # Obtener información de la cuenta con reintentos
                    for info_attempt in range(3):
                        self.account_info = mt5.account_info()
                        if self.account_info:
                            logger.info(f"✅ Conexión MT5 exitosa!")
                            logger.info(f"  - Cuenta: {self.account_info.login}")
                            logger.info(f"  - Balance: ${self.account_info.balance}")
                            logger.info(f"  - Nombre: {self.account_info.name}")
                            self._load_available_symbols()
                            return True
                        else:
                            logger.warning(f"Intento {info_attempt + 1}/3: No se pudo obtener información de la cuenta")
                            time.sleep(1)
                    
                    logger.error("No se pudo obtener información de la cuenta después de varios intentos")
                    return False
                        
                else:
                    error_code, error_desc = mt5.last_error()
                    logger.warning(f"Error en login MT5: {error_code} - {error_desc}")
                
                if attempt < self.max_retries - 1:
                    logger.info(f"Reintentando en {self.retry_delay} segundos...")
                    time.sleep(self.retry_delay)
            
            logger.error("No se pudo conectar a MT5 después de todos los intentos")
            return False
            
        except Exception as e:
            logger.error(f"Excepción en conexión MT5: {str(e)}")
            import traceback
            traceback.print_exc()
            return False
    
    def get_account_info(self) -> Optional[Dict[str, Any]]:
        """
        Obtener información de la cuenta conectada
        
        Returns:
            Dict con información de la cuenta o None si no hay conexión
        """
        if not self.is_connected:
            logger.error("No hay conexión activa con MT5")
            return None
        
        try:
            account_info = mt5.account_info()
            if account_info:
                return {
                    'login': account_info.login,
                    'balance': account_info.balance,
                    'equity': account_info.equity,
                    'name': account_info.name,
                    'server': account_info.server,
                    'currency': account_info.currency,
                    'leverage': account_info.leverage,
                    'margin': account_info.margin,
                    'margin_free': account_info.margin_free,
                    'margin_level': account_info.margin_level
                }
            else:
                logger.error("No se pudo obtener información de la cuenta")
                return None
        except Exception as e:
            logger.error(f"Error obteniendo información de cuenta: {str(e)}")
            return None
    
    def disconnect(self):
        """
        Desconectar de MT5
        """
        if self.is_connected:
            mt5.shutdown()
            self.is_connected = False
            logger.info("Desconectado de MT5")
    
    def _load_available_symbols(self):
        """
        Cargar símbolos disponibles en el servidor
        """
        try:
            symbols = mt5.symbols_get()
            if symbols:
                self.available_symbols = [symbol.name for symbol in symbols]
                logger.info(f"Símbolos disponibles: {len(self.available_symbols)}")
                logger.info(f"Primeros 10 símbolos: {self.available_symbols[:10]}")
            else:
                logger.warning("No se encontraron símbolos disponibles")
        except Exception as e:
            logger.error(f"Error cargando símbolos: {str(e)}")
    
    def get_historical_data(self, symbol: str, timeframe: int, start_date: datetime, end_date: datetime) -> Optional[pd.DataFrame]:
        """
        Obtener datos históricos reales de MT5
        
        Args:
            symbol: Símbolo (ej: 'EURUSD')
            timeframe: Timeframe MT5 (ej: mt5.TIMEFRAME_H1)
            start_date: Fecha inicial
            end_date: Fecha final
        
        Returns:
            DataFrame con datos OHLCV reales
        """
        if not self.is_connected:
            logger.error("No hay conexión con MT5")
            return None
        
        try:
            logger.info(f"Descargando datos históricos para {symbol} - Timeframe: {timeframe}")
            logger.info(f"Rango: {start_date} a {end_date}")
            
            # Obtener datos históricos
            rates = mt5.copy_rates_range(symbol, timeframe, start_date, end_date)
            
            if rates is None or len(rates) == 0:
                logger.warning(f"No se encontraron datos para {symbol} en el rango especificado")
                return None
            
            # Convertir a DataFrame
            df = pd.DataFrame(rates)
            
            # Convertir timestamp a datetime
            df['time'] = pd.to_datetime(df['time'], unit='s')
            
            # Renombrar columnas para consistencia
            df = df.rename(columns={
                'time': 'timestamp',
                'open': 'open',
                'high': 'high', 
                'low': 'low',
                'close': 'close',
                'tick_volume': 'volume'
            })
            
            # Asegurar tipos de datos
            df['open'] = df['open'].astype(float)
            df['high'] = df['high'].astype(float)
            df['low'] = df['low'].astype(float)
            df['close'] = df['close'].astype(float)
            df['volume'] = df['volume'].astype(int)
            
            # Ordenar por timestamp
            df = df.sort_values('timestamp').reset_index(drop=True)
            
            logger.info(f"Datos descargados exitosamente: {len(df)} registros")
            logger.info(f"Rango de fechas: {df['timestamp'].min()} a {df['timestamp'].max()}")
            
            return df
            
        except Exception as e:
            logger.error(f"Error descargando datos históricos: {str(e)}")
            return None
    
    def get_current_price(self, symbol: str) -> Optional[Dict[str, float]]:
        """
        Obtener precio actual del símbolo
        """
        if not self.is_connected:
            logger.error("No hay conexión con MT5")
            return None
        
        try:
            tick = mt5.symbol_info_tick(symbol)
            if tick:
                return {
                    'bid': tick.bid,
                    'ask': tick.ask,
                    'time': tick.time
                }
            else:
                logger.warning(f"No se pudo obtener precio actual para {symbol}")
                return None
                
        except Exception as e:
            logger.error(f"Error obteniendo precio actual: {str(e)}")
            return None
    
    def get_symbol_info(self, symbol: str) -> Optional[Dict[str, Any]]:
        """
        Obtener información del símbolo
        """
        if not self.is_connected:
            logger.error("No hay conexión con MT5")
            return None
        
        try:
            info = mt5.symbol_info(symbol)
            if info:
                return {
                    'name': info.name,
                    'spread': info.spread,
                    'point': info.point,
                    'digits': info.digits,
                    'volume_min': info.volume_min,
                    'volume_max': info.volume_max,
                    'volume_step': info.volume_step
                }
            else:
                logger.warning(f"No se pudo obtener información para {symbol}")
                return None
                
        except Exception as e:
            logger.error(f"Error obteniendo información del símbolo: {str(e)}")
            return None
    
    def validate_data_integrity(self, df: pd.DataFrame, symbol: str) -> bool:
        """
        Validar la integridad de los datos descargados
        """
        try:
            if df is None or df.empty:
                logger.error("DataFrame vacío o nulo")
                return False
            
            # Verificar columnas requeridas
            required_columns = ['timestamp', 'open', 'high', 'low', 'close', 'volume']
            missing_columns = [col for col in required_columns if col not in df.columns]
            if missing_columns:
                logger.error(f"Columnas faltantes: {missing_columns}")
                return False
            
            # Verificar valores no nulos
            null_counts = df[required_columns].isnull().sum()
            if null_counts.any():
                logger.error(f"Valores nulos encontrados:\n{null_counts}")
                return False
            
            # Verificar consistencia de precios
            price_inconsistent = (df['low'] > df['high']).any()
            if price_inconsistent:
                logger.error("Inconsistencia en precios: low > high")
                return False
            
            # Verificar que close está dentro del rango
            close_outside_range = ((df['close'] < df['low']) | (df['close'] > df['high'])).any()
            if close_outside_range:
                logger.error("Close fuera del rango low-high")
                return False
            
            # Verificar volumen positivo
            negative_volume = (df['volume'] < 0).any()
            if negative_volume:
                logger.error("Volumen negativo encontrado")
                return False
            
            # Verificar duplicados
            duplicate_timestamps = df['timestamp'].duplicated().sum()
            if duplicate_timestamps > 0:
                logger.error(f"Timestamps duplicados encontrados: {duplicate_timestamps}")
                return False
            
            logger.info(f"Validación de integridad exitosa para {symbol}: {len(df)} registros")
            return True
            
        except Exception as e:
            logger.error(f"Error en validación de integridad: {str(e)}")
            return False
    
    def get_timeframe_constant(self, timeframe_str: str) -> int:
        """
        Convertir string de timeframe a constante MT5
        """
        timeframe_map = {
            'M1': mt5.TIMEFRAME_M1,
            'M5': mt5.TIMEFRAME_M5,
            'M15': mt5.TIMEFRAME_M15,
            'M30': mt5.TIMEFRAME_M30,
            'H1': mt5.TIMEFRAME_H1,
            'H4': mt5.TIMEFRAME_H4,
            'D1': mt5.TIMEFRAME_D1,
            'W1': mt5.TIMEFRAME_W1,
            'MN1': mt5.TIMEFRAME_MN1
        }
        
        return timeframe_map.get(timeframe_str, mt5.TIMEFRAME_H1)


# Función auxiliar para conectar con MT5
def connect_mt5_real_data(config: Dict[str, Any] = None) -> Optional[MT5RealConnection]:
    """
    Conectar con MT5 y obtener datos reales
    """
    try:
        mt5_conn = MT5RealConnection(config)
        
        if mt5_conn.connect():
            logger.info("Conexión MT5 establecida exitosamente")
            return mt5_conn
        else:
            logger.error("No se pudo establecer conexión con MT5")
            return None
            
    except Exception as e:
        logger.error(f"Error conectando con MT5: {str(e)}")
        return None