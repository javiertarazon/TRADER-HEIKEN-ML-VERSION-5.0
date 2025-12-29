#!/usr/bin/env python3
"""
MT5 Data Downloader - Descarga datos de acciones desde MetaTrader 5
"""
import pandas as pd
import numpy as np
import time
from datetime import datetime, timedelta
from typing import Optional, Dict, Any, List, Tuple
from utils.logger import get_logger
import os
from pathlib import Path
import yaml
from types import SimpleNamespace
from dotenv import load_dotenv

# Flag para verificar disponibilidad de MT5
MT5_AVAILABLE = False
try:
    import MetaTrader5 as mt5
    MT5_AVAILABLE = True
except ImportError:
    MT5_AVAILABLE = False

class MT5Downloader:
    """Clase para descargar datos históricos de MetaTrader 5"""
    
    def __init__(self, config=None):
        """Inicializa el downloader de MT5"""
        self.logger = get_logger(__name__)
        self.config = config
        self.connected = False
        self.max_retries = getattr(config, 'max_retries', 3) if hasattr(config, 'max_retries') else 3
        self.retry_delay = getattr(config, 'retry_delay', 5) if hasattr(config, 'retry_delay') else 5

    def initialize(self) -> bool:
        """Inicializa la conexión con MT5"""
        if not MT5_AVAILABLE:
            self.logger.warning("MT5 no disponible")
            return False

        try:
            if not mt5.initialize():
                self.logger.error(f"Error al inicializar MT5: {mt5.last_error()}")
                return False

            # Login si se proporcionan credenciales
            if hasattr(self.config, 'mt5') and self.config.mt5.login:
                if not mt5.login(
                    self.config.mt5.login,
                    password=self.config.mt5.password,
                    server=self.config.mt5.server
                ):
                    self.logger.error(f"Error en login MT5: {mt5.last_error()}")
                    return False

            self.connected = True
            self.logger.info("MT5 conectado correctamente")
            # Loguear cantidad de símbolos disponibles para diagnóstico
            try:
                symbols = mt5.symbols_get()
                if symbols:
                    self.logger.info(f"MT5 símbolos disponibles: {len(symbols)}")
                    # Muestra algunos ejemplos para debugging rápido
                    sample = [s.name for s in symbols[:10]]
                    self.logger.debug(f"Ejemplos símbolos MT5: {sample}")
            except Exception as lsym:
                self.logger.debug(f"No se pudieron listar símbolos MT5: {lsym}")
            return True

        except Exception as e:
            self.logger.error(f"Error inicializando MT5: {e}")
            return False

    def shutdown(self):
        """Cierra la conexión con MT5"""
        if MT5_AVAILABLE and self.connected:
            mt5.shutdown()
            self.connected = False
            self.logger.info("MT5 desconectado")

    def _retry_operation(self, operation, *args, **kwargs):
        """Ejecuta una operación con reintentos"""
        for attempt in range(self.max_retries):
            try:
                return operation(*args, **kwargs)
            except Exception as e:
                if attempt < self.max_retries - 1:
                    self.logger.warning(f"Intento {attempt + 1} falló: {e}. Reintentando en {self.retry_delay}s...")
                    time.sleep(self.retry_delay)
                else:
                    self.logger.error(f"Todos los intentos fallaron: {e}")
                    raise e

    def download_symbol_data(self, symbol: str, timeframe: str, start_date: str, end_date: str) -> Optional[pd.DataFrame]:
        """
        Descarga datos históricos de un símbolo desde MT5 con estrategia mejorada

        Args:
            symbol: Símbolo (ej: "AAPL.US", "TSLA.US", "BTC/USD")
            timeframe: Timeframe (ej: "1h", "1d")
            start_date: Fecha inicio (YYYY-MM-DD)
            end_date: Fecha fin (YYYY-MM-DD)

        Returns:
            DataFrame con datos OHLCV o None si falla
        """
        if not self.connected:
            self.logger.error("MT5 no está conectado")
            return None

        try:
            # Convertir símbolo del formato config al formato MT5 si es necesario
            original_config_symbol = symbol
            symbol = self.convert_config_symbol_to_mt5(symbol)
            self.logger.info(f"MT5: Convertido símbolo '{original_config_symbol}' → '{symbol}'")

            # Convertir timeframe a MT5
            mt5_timeframe = self._convert_timeframe(timeframe)
            if mt5_timeframe is None:
                self.logger.error(f"Timeframe no soportado: {timeframe}")
                return None

            # Convertir fechas
            start_dt = datetime.strptime(start_date, "%Y-%m-%d")
            end_dt = datetime.strptime(end_date, "%Y-%m-%d")

            # ESTRATEGIA MEJORADA: Extender rangos de manera inteligente
            # Para acciones, extender 1 año antes del inicio solicitado para obtener contexto,
            # pero no tanto como para descargar datos irrelevantes
            if symbol.endswith(('_US', '.US')) or '.' in symbol:
                # Para acciones: 1 año antes del inicio solicitado
                extended_start = start_dt - timedelta(days=365)
                self.logger.info(f"MT5 Acciones: Extendiendo 1 año: {start_date} a {end_date} → {extended_start.strftime('%Y-%m-%d')} a {end_date}")
            else:
                # Para forex: mantener 1 año de extensión
                extended_start = start_dt - timedelta(days=365)
                self.logger.info(f"MT5 Forex: Extendiendo 1 año: {start_date} a {end_date} → {extended_start.strftime('%Y-%m-%d')} a {end_date}")

            # Verificar símbolo disponible y realizar alias si es necesario
            original_symbol = symbol
            available_symbols = set(self.get_available_symbols())
            if symbol not in available_symbols:
                # Estrategias de alias mejoradas para acciones
                alias_candidates = []

                # 1. Reemplazar '_' por '.' (ej: AAPL_US -> AAPL.US)
                if '_' in symbol:
                    alias_candidates.append(symbol.replace('_', '.'))

                # 2. Para acciones, intentar sin sufijo (ej: NVDA_US -> NVDA)
                if symbol.endswith('_US'):
                    base_symbol = symbol[:-3]  # Remover '_US'
                    alias_candidates.extend([base_symbol, f"{base_symbol}.US", f"{base_symbol}."])

                # 3. Para forex, intentar variaciones
                elif symbol.replace('_', '').upper() in ['EURUSD', 'USDJPY', 'GBPUSD', 'USDCHF', 'AUDUSD', 'USDCAD', 'NZDUSD', 'EURGBP', 'EURJPY', 'GBPJPY']:
                    # Forex normalmente no necesita alias, pero algunos brokers usan diferentes formatos
                    pass

                # Intentar cada alias candidato
                for alias in alias_candidates:
                    if alias in available_symbols:
                        self.logger.info(f"Alias MT5: usando '{alias}' en lugar de '{symbol}'")
                        symbol = alias
                        break
                else:
                    self.logger.warning(f"Símbolo {symbol} no encontrado en MT5 después de probar {len(alias_candidates)} aliases. Total símbolos disponibles: {len(available_symbols)}")
                    # Log algunos símbolos disponibles para debug
                    sample_symbols = sorted(list(available_symbols))[:10]
                    self.logger.info(f"Símbolos disponibles (muestra): {sample_symbols}")
                    return None

            # Seleccionar símbolo (algunos brokers requieren symbol_select)
            try:
                if MT5_AVAILABLE:
                    mt5.symbol_select(symbol, True)
            except Exception as se:
                self.logger.debug(f"symbol_select fallo para {symbol}: {se}")

            # ESTRATEGIA MEJORADA: Intentar descarga con estrategias optimizadas
            # Para acciones necesitamos más datos en el período solicitado
            if symbol.endswith(('_US', '.US')) or '.' in symbol:
                # Estrategias agresivas para acciones enfocadas en período actual
                download_strategies = [
                    (extended_start, end_dt, "rango extendido 1 año"),
                    (start_dt - timedelta(days=180), end_dt, "6 meses extendidos"),
                    (start_dt - timedelta(days=90), end_dt, "3 meses extendidos"),
                    (start_dt, end_dt, "rango solicitado"),
                    # Estrategia adicional: intentar rangos más amplios si MT5 tiene limitaciones
                    (start_dt - timedelta(days=545), end_dt, "18 meses extendidos"),
                ]
            else:
                # Estrategias estándar para forex
                download_strategies = [
                    (extended_start, end_dt, "rango extendido"),
                    (start_dt - timedelta(days=180), end_dt, "6 meses extendidos"),
                    (start_dt - timedelta(days=90), end_dt, "3 meses extendidos"),
                    (start_dt, end_dt, "rango solicitado")
                ]

            best_result = None
            max_candles = 0

            for attempt_start, attempt_end, strategy_name in download_strategies:
                try:
                    self.logger.info(f"MT5: Intentando estrategia '{strategy_name}' para {symbol}")

                    # Descargar datos con reintentos
                    rates = self._retry_operation(
                        mt5.copy_rates_range,
                        symbol,
                        mt5_timeframe,
                        attempt_start,
                        attempt_end
                    )

                    if rates is None or len(rates) == 0:
                        self.logger.warning(f"No se encontraron datos para {symbol} con estrategia '{strategy_name}'")
                        continue

                    # Convertir a DataFrame
                    df = pd.DataFrame(rates)
                    df['timestamp'] = pd.to_datetime(df['time'], unit='s')

                    # Filtrar solo el rango solicitado original
                    df_filtered = df[(df['timestamp'] >= start_dt) & (df['timestamp'] <= end_dt)].copy()

                    if df_filtered.empty:
                        self.logger.warning(f"Estrategia '{strategy_name}': No hay datos en el rango solicitado")
                        continue

                    # Renombrar columnas para consistencia
                    df_filtered = df_filtered.rename(columns={
                        'open': 'open',
                        'high': 'high',
                        'low': 'low',
                        'close': 'close',
                        'tick_volume': 'volume'
                    })

                    # Mantener solo columnas necesarias
                    df_filtered = df_filtered[['timestamp', 'open', 'high', 'low', 'close', 'volume']]

                    # Verificar que tenemos datos válidos
                    if len(df_filtered) > max_candles:
                        max_candles = len(df_filtered)
                        best_result = df_filtered
                        self.logger.info(f"Estrategia '{strategy_name}': {len(df_filtered)} velas (MEJOR RESULTADO)")

                    # Si ya tenemos suficientes datos, no continuar
                    if len(df_filtered) >= 1000:  # Umbral arbitrario de "suficientes datos"
                        self.logger.info(f"Estrategia '{strategy_name}': Suficientes datos obtenidos, deteniendo búsqueda")
                        break

                except Exception as e:
                    self.logger.warning(f"Error en estrategia '{strategy_name}' para {symbol}: {e}")
                    continue

            if best_result is None or best_result.empty:
                self.logger.error(f"No se pudieron obtener datos para {symbol} con ninguna estrategia")
                return None

            self.logger.info(f"Datos descargados: {symbol} - {len(best_result)} velas (original: {original_symbol}) usando mejor estrategia")
            return best_result

        except Exception as e:
            self.logger.error(f"Error descargando {symbol}: {e}")
            return None

    def _convert_timeframe(self, timeframe: str) -> Optional[int]:
        """Convierte timeframe string a constante MT5. Soporta formatos MT5 (M15) y estándar (15m)"""
        if not MT5_AVAILABLE:
            return None

        # Normalizar timeframe primero
        from utils.market_sessions import normalize_timeframe
        tf = normalize_timeframe(timeframe)

        mapping = {
            '1m': mt5.TIMEFRAME_M1,
            '5m': mt5.TIMEFRAME_M5,
            '15m': mt5.TIMEFRAME_M15,
            '30m': mt5.TIMEFRAME_M30,
            '1h': mt5.TIMEFRAME_H1,
            '4h': mt5.TIMEFRAME_H4,
            '1d': mt5.TIMEFRAME_D1,
            '1w': mt5.TIMEFRAME_W1,
            '1M': mt5.TIMEFRAME_MN1
        }
        return mapping.get(tf)

    def get_available_symbols(self) -> List[str]:
        """Obtiene lista de símbolos disponibles"""
        if not self.connected:
            return []

        try:
            symbols = mt5.symbols_get()
            return [s.name for s in symbols] if symbols else []
        except Exception as e:
            self.logger.error(f"Error obteniendo símbolos: {e}")
            return []

    def convert_config_symbol_to_mt5(self, config_symbol: str) -> str:
        """
        Convierte un símbolo del formato config (con "/") al formato MT5

        Args:
            config_symbol: Símbolo en formato config (ej: "BTC/USD", "EUR/USD", "AAPL/US")

        Returns:
            Símbolo en formato MT5 (ej: "BTCUSD", "EURUSD", "AAPL.US")
        """
        if '/' not in config_symbol:
            return config_symbol

        base, quote = config_symbol.split('/', 1)

        # Mapeos especiales para criptomonedas MT5
        crypto_mappings = {
            ('BTC', 'USD'): 'BTCUSD',
            ('ETH', 'USD'): 'ETHUSD',
            ('ADA', 'USD'): 'ADAUSD',
            ('DOT', 'USD'): 'DOTUSD',
            ('MATIC', 'USD'): 'MATICUSD',
            ('AVAX', 'USD'): 'AVAXUSD',
            ('LINK', 'USD'): 'LINKUSD',
            ('UNI', 'USD'): 'UNIUSD',
            ('SOL', 'USD'): 'SOLUSD',
            ('LTC', 'USD'): 'LTCUSD',
            ('XRP', 'USD'): 'XRPUSD',
            ('DOGE', 'USD'): 'DOGEUSD'
        }

        # Forex directo
        if quote.upper() in ['USD', 'EUR', 'GBP', 'JPY', 'CHF', 'CAD', 'AUD', 'NZD']:
            return f"{base}{quote}"

        # Acciones (mantener formato .US)
        if quote.upper() == 'US':
            return f"{base}.US"

        # Buscar en mapeos de cripto
        key = (base.upper(), quote.upper())
        if key in crypto_mappings:
            return crypto_mappings[key]

        # Fallback: intentar formato directo
        return f"{base}{quote}"


def _dict_to_obj(d: Any) -> Any:
    """Convierte recursivamente dicts a SimpleNamespace para acceso con puntos."""
    if isinstance(d, dict):
        ns = SimpleNamespace()
        for k, v in d.items():
            setattr(ns, k, _dict_to_obj(v))
        return ns
    if isinstance(d, list):
        return [_dict_to_obj(x) for x in d]
    return d


def run_download_from_config(
    config_path: Optional[str] = None,
    symbol: Optional[str] = None,
    timeframe: str = "15m",
    days: int = 365,
    output_dir: Optional[str] = None,
) -> Optional[str]:
    """
    Helper que carga la configuración central y descarga datos desde MT5 usando MT5Downloader.

    - Busca la config en `descarga_datos/config/config.yaml` por defecto.
    - Carga variables de entorno desde `descarga_datos/.env` si existe.
    - Descarga `days` días hasta hoy en el `timeframe` indicado y guarda CSV en `descarga_datos/data/csv/`.

    Retorna la ruta al CSV si la descarga fue exitosa, o None si falló.
    """
    # Determinar paths por defecto
    repo_root = Path(__file__).parent.parent
    if config_path is None:
        config_path = repo_root / "config" / "config.yaml"
    else:
        config_path = Path(config_path)

    # Cargar .env si existe
    env_path = repo_root / ".env"
    if env_path.exists():
        load_dotenv(dotenv_path=env_path)

    # Cargar YAML
    if not config_path.exists():
        raise FileNotFoundError(f"Config no encontrada en {config_path}")

    with open(config_path, 'r', encoding='utf-8') as f:
        cfg_raw = yaml.safe_load(f)

    cfg = _dict_to_obj(cfg_raw if cfg_raw else {})

    # Determinar símbolo predeterminado si no pasa uno
    if symbol is None:
        try:
            # Preferir lista de símbolos en config (buscar en backtesting.symbols y raíz)
            if hasattr(cfg, 'backtesting') and hasattr(cfg.backtesting, 'symbols') and isinstance(cfg.backtesting.symbols, list) and len(cfg.backtesting.symbols) > 0:
                symbol = cfg.backtesting.symbols[0]
            elif hasattr(cfg, 'symbols') and isinstance(cfg.symbols, list) and len(cfg.symbols) > 0:
                symbol = cfg.symbols[0]
            elif hasattr(cfg, 'mt5') and hasattr(cfg.mt5, 'default_symbol'):
                symbol = cfg.mt5.default_symbol
        except Exception:
            symbol = None

    if symbol is None:
        raise ValueError("No se pudo determinar el símbolo a descargar. Proporciona `symbol` o añade `symbols` en la config.")

    # Preparar output dir
    if output_dir is None:
        output_dir = repo_root / "data" / "csv"
    else:
        output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Inicializar downloader
    downloader = MT5Downloader(config=cfg)
    # Adjuntar config al downloader para compatibilidad con initialize()
    downloader.config = cfg

    ok = downloader.initialize()
    if not ok:
        downloader.logger.error("No fue posible inicializar MT5. Abortando descarga.")
        return None

    end_date = datetime.utcnow().date()
    start_date = end_date - timedelta(days=days)

    downloader.logger.info(f"Descargando {symbol} desde {start_date} hasta {end_date} en {timeframe}")
    df = downloader.download_symbol_data(symbol, timeframe, start_date.isoformat(), end_date.isoformat())

    if df is None or df.empty:
        downloader.logger.error("Descarga fallida: dataframe vacío")
        downloader.shutdown()
        return None

    # Guardar CSV
    safe_symbol = str(symbol).replace('/', '_').replace(' ', '_')
    csv_name = f"{safe_symbol}_{timeframe}_{start_date.isoformat()}_{end_date.isoformat()}.csv"
    csv_path = output_dir / csv_name
    df.to_csv(csv_path, index=False)
    downloader.logger.info(f"Datos guardados en {csv_path}")

    downloader.shutdown()
    return str(csv_path)


if __name__ == "__main__":
    # Ejecución rápida local para desarrolladores: descarga 365 días del símbolo principal
    try:
        path = run_download_from_config()
        if path:
            print(f"CSV generado: {path}")
        else:
            print("No se generó CSV. Revisa logs.")
    except Exception as e:
        print(f"Error ejecutando downloader: {e}")
