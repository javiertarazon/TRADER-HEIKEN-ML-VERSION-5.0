"""
Módulo de detección de patrones de velas japonesas.
Implementaciones eficientes usando pandas/numpy.
"""

import pandas as pd
import numpy as np

class CandlestickPatterns:
    """Clase para detectar patrones de velas japonesas."""

    @staticmethod
    def detect_all_patterns(df: pd.DataFrame) -> pd.DataFrame:
        """Detecta todos los patrones soportados y añade columnas al DataFrame."""
        df_patterns = pd.DataFrame(index=df.index)
        
        # Patrones individuales
        df_patterns['pattern_doji'] = CandlestickPatterns.is_doji(df)
        df_patterns['pattern_hammer'] = CandlestickPatterns.is_hammer(df)
        df_patterns['pattern_shooting_star'] = CandlestickPatterns.is_shooting_star(df)
        
        # Patrones de dos velas
        df_patterns['pattern_engulfing_bullish'] = CandlestickPatterns.is_engulfing_bullish(df)
        df_patterns['pattern_engulfing_bearish'] = CandlestickPatterns.is_engulfing_bearish(df)
        
        # Patrones de tres velas
        df_patterns['pattern_morning_star'] = CandlestickPatterns.is_morning_star(df)
        df_patterns['pattern_evening_star'] = CandlestickPatterns.is_evening_star(df)
        
        return df_patterns

    @staticmethod
    def is_doji(df: pd.DataFrame, threshold: float = 0.1) -> pd.Series:
        """Detecta velas Doji (cuerpo muy pequeño en relación al rango total)."""
        body = abs(df['close'] - df['open'])
        candle_range = df['high'] - df['low']
        # Evitar división por cero
        is_doji = (body <= (candle_range * threshold)) & (candle_range > 0)
        return is_doji.astype(int)

    @staticmethod
    def is_hammer(df: pd.DataFrame) -> pd.Series:
        """Detecta el patrón Martillo (Hammer)."""
        body = abs(df['close'] - df['open'])
        lower_wick = np.where(df['close'] > df['open'], df['open'] - df['low'], df['close'] - df['low'])
        upper_wick = np.where(df['close'] > df['open'], df['high'] - df['close'], df['high'] - df['open'])
        
        # Cuerpo pequeño, mecha inferior larga (al menos 2x cuerpo), mecha superior corta
        is_hammer = (lower_wick >= 2 * body) & (upper_wick <= body * 0.5) & (body > 0)
        return is_hammer.astype(int)

    @staticmethod
    def is_shooting_star(df: pd.DataFrame) -> pd.Series:
        """Detecta el patrón Estrella Fugaz (Shooting Star)."""
        body = abs(df['close'] - df['open'])
        lower_wick = np.where(df['close'] > df['open'], df['open'] - df['low'], df['close'] - df['low'])
        upper_wick = np.where(df['close'] > df['open'], df['high'] - df['close'], df['high'] - df['open'])
        
        # Cuerpo pequeño, mecha superior larga (al menos 2x cuerpo), mecha inferior corta
        is_shooting_star = (upper_wick >= 2 * body) & (lower_wick <= body * 0.5) & (body > 0)
        return is_shooting_star.astype(int)

    @staticmethod
    def is_engulfing_bullish(df: pd.DataFrame) -> pd.Series:
        """Detecta envolvente alcista (Bullish Engulfing)."""
        prev_open = df['open'].shift(1)
        prev_close = df['close'].shift(1)
        curr_open = df['open']
        curr_close = df['close']
        
        is_bullish = (prev_close < prev_open) & \
                     (curr_close > curr_open) & \
                     (curr_open <= prev_close) & \
                     (curr_close >= prev_open) & \
                     ((curr_close - curr_open) > (prev_open - prev_close))
        
        return is_bullish.fillna(False).astype(int)

    @staticmethod
    def is_engulfing_bearish(df: pd.DataFrame) -> pd.Series:
        """Detecta envolvente bajista (Bearish Engulfing)."""
        prev_open = df['open'].shift(1)
        prev_close = df['close'].shift(1)
        curr_open = df['open']
        curr_close = df['close']
        
        is_bearish = (prev_close > prev_open) & \
                     (curr_close < curr_open) & \
                     (curr_open >= prev_close) & \
                     (curr_close <= prev_open) & \
                     ((curr_open - curr_close) > (prev_close - prev_open))
        
        return is_bearish.fillna(False).astype(int)

    @staticmethod
    def is_morning_star(df: pd.DataFrame) -> pd.Series:
        """Detecta el patrón Estrella de la Mañana (Morning Star)."""
        v1_open = df['open'].shift(2)
        v1_close = df['close'].shift(2)
        v2_open = df['open'].shift(1)
        v2_close = df['close'].shift(1)
        v3_open = df['open']
        v3_close = df['close']
        
        # Vela 1: Bajista fuerte
        # Vela 2: Indecisión (Doji o similar) con gap (opcional para crypto/forex)
        # Vela 3: Alcista fuerte
        is_morning = (v1_close < v1_open) & \
                     (abs(v2_close - v2_open) < abs(v1_open - v1_close) * 0.3) & \
                     (v3_close > v3_open) & \
                     (v3_close > (v1_open + v1_close) / 2)
        
        return is_morning.fillna(False).astype(int)

    @staticmethod
    def is_evening_star(df: pd.DataFrame) -> pd.Series:
        """Detecta el patrón Estrella del Atardecer (Evening Star)."""
        v1_open = df['open'].shift(2)
        v1_close = df['close'].shift(2)
        v2_open = df['open'].shift(1)
        v2_close = df['close'].shift(1)
        v3_open = df['open']
        v3_close = df['close']
        
        # Vela 1: Alcista fuerte
        # Vela 2: Indecisión
        # Vela 3: Bajista fuerte
        is_evening = (v1_close > v1_open) & \
                     (abs(v2_close - v2_open) < abs(v1_close - v1_open) * 0.3) & \
                     (v3_close < v3_open) & \
                     (v3_close < (v1_open + v1_close) / 2)
        
        return is_evening.fillna(False).astype(int)
