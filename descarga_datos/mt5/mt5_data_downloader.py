"""
Módulo de descarga de datos históricos reales desde MT5
Utiliza exclusivamente datos auténticos de MetaTrader 5
"""

import os
import time
import logging
from typing import Optional, Dict, Any, List
from datetime import datetime, timedelta
import pandas as pd
from pathlib import Path

from mt5.mt5_real_connection import MT5RealConnection, connect_mt5_real_data
from utils.storage import DataStorage

logger = logging.getLogger(__name__)

class MT5DataDownloader:
    """
    Descargador de datos históricos reales desde MT5
    """
    
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        self.mt5_connection: Optional[MT5RealConnection] = None
        self.data_storage = DataStorage()
        
        # Configuración de descarga
        self.batch_size_days = getattr(self.config, 'batch_size_days', 90)  # MT5 limita descargas grandes
        self.rate_limit_delay = getattr(self.config, 'rate_limit_delay', 1)  # Segundos entre descargas
        
        logger.info("MT5DataDownloader inicializado - Usando datos reales de MT5")
    
    def connect_to_mt5(self) -> bool:
        """
        Conectar con MT5 usando credenciales reales
        """
        try:
            logger.info("Conectando con MT5 para descarga de datos reales...")
            
            # Conectar usando el módulo de conexión real
            self.mt5_connection = connect_mt5_real_data(self.config)
            
            if self.mt5_connection and self.mt5_connection.is_connected:
                logger.info("Conexión MT5 establecida para descarga de datos")
                return True
            else:
                logger.error("No se pudo conectar con MT5")
                return False
                
        except Exception as e:
            logger.error(f"Error conectando con MT5: {str(e)}")
            return False
    
    def disconnect_from_mt5(self):
        """
        Desconectar de MT5
        """
        if self.mt5_connection:
            self.mt5_connection.disconnect()
            self.mt5_connection = None
            logger.info("Desconectado de MT5")
    
    def download_historical_data(
        self, 
        symbol: str, 
        timeframe: str, 
        start_date: datetime, 
        end_date: datetime,
        save_to_storage: bool = True
    ) -> Optional[pd.DataFrame]:
        """
        Descargar datos históricos reales de MT5
        
        Args:
            symbol: Símbolo (ej: 'EURUSD')
            timeframe: Timeframe ('M1', 'M5', 'H1', 'H4', 'D1')
            start_date: Fecha inicial
            end_date: Fecha final
            save_to_storage: Guardar en almacenamiento local
        
        Returns:
            DataFrame con datos OHLCV reales
        """
        if not self.mt5_connection or not self.mt5_connection.is_connected:
            logger.error("No hay conexión activa con MT5")
            return None
        
        try:
            logger.info(f"Descargando datos históricos para {symbol} - Timeframe: {timeframe}")
            logger.info(f"Rango: {start_date} a {end_date}")
            
            # Convertir timeframe a constante MT5
            mt5_timeframe = self.mt5_connection.get_timeframe_constant(timeframe)
            
            # Descargar en lotes para evitar límites de MT5
            all_data = []
            current_start = start_date
            
            while current_start < end_date:
                current_end = min(current_start + timedelta(days=self.batch_size_days), end_date)
                
                logger.info(f"Descargando lote: {current_start} a {current_end}")
                
                # Descargar datos del lote actual
                batch_data = self.mt5_connection.get_historical_data(
                    symbol=symbol,
                    timeframe=mt5_timeframe,
                    start_date=current_start,
                    end_date=current_end
                )
                
                if batch_data is not None and not batch_data.empty:
                    all_data.append(batch_data)
                    logger.info(f"Lote descargado: {len(batch_data)} registros")
                else:
                    logger.warning(f"Sin datos para el lote {current_start} a {current_end}")
                
                # Avanzar al siguiente lote
                current_start = current_end + timedelta(minutes=1)
                
                # Pausa para respetar límites de tasa
                if current_start < end_date:
                    time.sleep(self.rate_limit_delay)
            
            if not all_data:
                logger.error("No se descargaron datos en ningún lote")
                return None
            
            # Combinar todos los lotes
            combined_data = pd.concat(all_data, ignore_index=True)
            combined_data = combined_data.sort_values('timestamp').reset_index(drop=True)
            
            # Eliminar duplicados
            combined_data = combined_data.drop_duplicates(subset=['timestamp'])
            
            # Validar integridad
            if not self.mt5_connection.validate_data_integrity(combined_data, symbol):
                logger.error("Validación de integridad falló")
                return None
            
            logger.info(f"Descarga completada: {len(combined_data)} registros totales")
            logger.info(f"Rango: {combined_data['timestamp'].min()} a {combined_data['timestamp'].max()}")
            
            # Guardar en almacenamiento local
            if save_to_storage:
                self._save_to_local_storage(combined_data, symbol, timeframe)
            
            return combined_data
            
        except Exception as e:
            logger.error(f"Error descargando datos históricos: {str(e)}")
            return None
    
    def _save_to_local_storage(self, df: pd.DataFrame, symbol: str, timeframe: str):
        """
        Guardar datos en almacenamiento local seguro
        """
        try:
            # Crear tabla con nombre estándar
            table_name = f"{symbol.replace('/', '_')}_{timeframe}"
            
            # Guardar en SQLite
            self.data_storage.save_dataframe(df, table_name)
            
            # También guardar como CSV para respaldo
            csv_path = Path("data/mt5_real_data") / f"{table_name}.csv"
            csv_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(csv_path, index=False)
            
            logger.info(f"Datos guardados en: SQLite({table_name}) y CSV({csv_path})")
            
        except Exception as e:
            logger.error(f"Error guardando datos en almacenamiento local: {str(e)}")
    
    def verify_mt5_data_authenticity(self, df: pd.DataFrame, symbol: str, timeframe: str) -> bool:
        """
        Verificar que los datos sean reales y auténticos de MT5
        """
        try:
            if df is None or df.empty:
                logger.error("DataFrame vacío")
                return False
            
            # Verificar características de datos reales
            min_records = 100  # Mínimo de registros esperados
            if len(df) < min_records:
                logger.warning(f"Pocos registros: {len(df)} (mínimo esperado: {min_records})")
            
            # Verificar volatilidad realista
            price_range = df['high'] - df['low']
            avg_range = price_range.mean()
            
            # Para EURUSD, rango típico por barra
            if 'EURUSD' in symbol:
                expected_min_range = 0.0001  # 1 pip mínimo
                expected_max_range = 0.0100  # 100 pips máximo típico
                
                if avg_range < expected_min_range:
                    logger.error(f"Rango promedio muy bajo: {avg_range} (mínimo esperado: {expected_min_range})")
                    return False
                
                if avg_range > expected_max_range:
                    logger.warning(f"Rango promedio muy alto: {avg_range} (máximo típico: {expected_max_range})")
            
            # Verificar distribución temporal
            time_diffs = df['timestamp'].diff().dropna()
            expected_diff = self._get_expected_time_diff(timeframe)
            
            if expected_diff:
                actual_diff = time_diffs.mode()[0] if not time_diffs.empty else None
                if actual_diff and abs(actual_diff.total_seconds() - expected_diff) > 60:  # 1 minuto de tolerancia
                    logger.warning(f"Diferencia temporal inusual: {actual_diff} (esperado: {timedelta(seconds=expected_diff)})")
            
            # Verificar que no sean datos sintéticos (patrones repetitivos)
            if self._detect_synthetic_patterns(df):
                logger.error("Patrones sintéticos detectados")
                return False
            
            logger.info(f"Verificación de autenticidad exitosa para {symbol} {timeframe}: {len(df)} registros")
            return True
            
        except Exception as e:
            logger.error(f"Error verificando autenticidad: {str(e)}")
            return False
    
    def _get_expected_time_diff(self, timeframe: str) -> Optional[int]:
        """
        Obtener diferencia temporal esperada en segundos
        """
        timeframe_seconds = {
            'M1': 60,
            'M5': 300,
            'M15': 900,
            'M30': 1800,
            'H1': 3600,
            'H4': 14400,
            'D1': 86400
        }
        return timeframe_seconds.get(timeframe)
    
    def _detect_synthetic_patterns(self, df: pd.DataFrame) -> bool:
        """
        Detectar patrones que indiquen datos sintéticos
        """
        try:
            # Verificar patrones repetitivos sospechosos
            if len(df) < 10:
                return False
            
            # Verificar si hay muchos valores idénticos consecutivos
            for col in ['open', 'high', 'low', 'close']:
                consecutive_equal = 0
                max_consecutive = 0
                
                for i in range(1, len(df)):
                    if df[col].iloc[i] == df[col].iloc[i-1]:
                        consecutive_equal += 1
                        max_consecutive = max(max_consecutive, consecutive_equal)
                    else:
                        consecutive_equal = 0
                
                # Más de 10 valores idénticos consecutivos es sospechoso
                if max_consecutive > 10:
                    logger.warning(f"Valores consecutivos idénticos detectados en {col}: {max_consecutive}")
                    return True
            
            return False
            
        except Exception as e:
            logger.error(f"Error detectando patrones sintéticos: {str(e)}")
            return False
    
    def get_data_summary(self, df: pd.DataFrame, symbol: str, timeframe: str) -> Dict[str, Any]:
        """
        Obtener resumen estadístico de los datos
        """
        try:
            summary = {
                'symbol': symbol,
                'timeframe': timeframe,
                'total_records': len(df),
                'date_range': {
                    'start': df['timestamp'].min(),
                    'end': df['timestamp'].max()
                },
                'price_stats': {
                    'min_low': df['low'].min(),
                    'max_high': df['high'].max(),
                    'avg_close': df['close'].mean(),
                    'volatility': df['close'].std()
                },
                'volume_stats': {
                    'total_volume': df['volume'].sum(),
                    'avg_volume': df['volume'].mean(),
                    'max_volume': df['volume'].max()
                }
            }
            
            return summary
            
        except Exception as e:
            logger.error(f"Error generando resumen: {str(e)}")
            return {}


def download_mt5_real_data(
    symbol: str = 'EURUSD',
    timeframe: str = 'H4',
    start_date: Optional[datetime] = None,
    end_date: Optional[datetime] = None,
    config: Optional[Dict[str, Any]] = None
) -> Optional[pd.DataFrame]:
    """
    Función principal para descargar datos reales de MT5
    
    Args:
        symbol: Símbolo a descargar
        timeframe: Timeframe ('M1', 'M5', 'H1', 'H4', 'D1')
        start_date: Fecha inicial (defecto: 90 días atrás)
        end_date: Fecha final (defecto: hoy)
        config: Configuración adicional
    
    Returns:
        DataFrame con datos reales de MT5
    """
    try:
        # Establecer fechas por defecto
        if end_date is None:
            end_date = datetime.now()
        if start_date is None:
            start_date = end_date - timedelta(days=90)
        
        # Crear descargador
        downloader = MT5DataDownloader(config)
        
        # Conectar con MT5
        if not downloader.connect_to_mt5():
            logger.error("No se pudo conectar con MT5")
            return None
        
        # Descargar datos
        df = downloader.download_historical_data(
            symbol=symbol,
            timeframe=timeframe,
            start_date=start_date,
            end_date=end_date
        )
        
        # Verificar autenticidad
        if df is not None:
            if downloader.verify_mt5_data_authenticity(df, symbol, timeframe):
                # Obtener resumen
                summary = downloader.get_data_summary(df, symbol, timeframe)
                logger.info(f"Resumen de datos MT5: {summary}")
                
                logger.info(f"Datos reales de MT5 descargados exitosamente: {len(df)} registros")
                return df
            else:
                logger.error("Los datos no pasaron la verificación de autenticidad")
                return None
        else:
            logger.error("No se pudieron descargar datos")
            return None
            
    except Exception as e:
        logger.error(f"Error en descarga de datos MT5: {str(e)}")
        return None
    finally:
        # Siempre desconectar
        if 'downloader' in locals():
            downloader.disconnect_from_mt5()


if __name__ == "__main__":
    # Configurar logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Ejemplo de uso
    print("Descargando datos reales de MT5...")
    df = download_mt5_real_data(
        symbol='EURUSD',
        timeframe='H4',
        start_date=datetime.now() - timedelta(days=30),
        end_date=datetime.now()
    )
    
    if df is not None:
        print(f"Datos descargados exitosamente: {len(df)} registros")
        print(df.head())
        print(f"Rango de fechas: {df['timestamp'].min()} a {df['timestamp'].max()}")
    else:
        print("Error descargando datos")