#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test script to check signal generation logic
"""

import asyncio
import os
import sys
import pandas as pd
import numpy as np

async def test_signal_generation():
    """Test signal generation logic"""
    try:
        import os
        import sys
        import pandas as pd
        import numpy as np
        import joblib

        # Import required modules
        sys.path.append(os.path.dirname(__file__))
        from utils.storage import ensure_data_availability
        from config.config_loader import load_config_from_yaml

        # Load config
        config = load_config_from_yaml()

        # Load data
        data = await ensure_data_availability('EURUSD', 'M15', '2025-01-01', '2025-12-31', config)

        if data is None or len(data) == 0:
            print("ERROR: No data loaded")
            return False

        print(f"Loaded {len(data)} rows of EURUSD M15 data")

        # Prepare data (calculate indicators)
        from strategies.ultra_detailed_heikin_ashi_ml_strategy import UltraDetailedHeikinAshiMLStrategy
        strategy = UltraDetailedHeikinAshiMLStrategy(
            config={'symbol': 'EURUSD', 'timeframe': 'M15'},
            initial_balance=1000
        )
        data_prepared = strategy._prepare_data(data.copy())
        print(f"Data prepared with {len(data_prepared)} rows")

        # Load model and get predictions
        models_dir = os.path.join(os.path.dirname(__file__), 'models', 'EURUSD')
        model_files = [f for f in os.listdir(models_dir) if f.startswith('RandomForest_') and f.endswith('.joblib')]
        latest_model = sorted(model_files)[-1]
        model_path = os.path.join(models_dir, latest_model)
        model_data = joblib.load(model_path)
        model = model_data['model'] if isinstance(model_data, dict) else model_data
        scaler = model_data['scaler'] if isinstance(model_data, dict) and 'scaler' in model_data else None

        # Prepare features
        from indicators.technical_indicators import TechnicalIndicators
        indicator = TechnicalIndicators(config)
        df = data_prepared.copy()
        df = indicator.calculate_all_indicators(df)

        # Calculate features exactly like in prepare_features
        df['returns'] = df['close'].pct_change()
        df['log_returns'] = np.log(df['close'] / df['close'].shift(1))
        df['volatility'] = df['returns'].rolling(window=20).std()
        df['ha_close'] = (df['open'] + df['high'] + df['low'] + df['close']) / 4
        df['ha_open'] = (df['open'].shift(1) + df['close'].shift(1)) / 2
        df['ha_high'] = df[['high', 'ha_open', 'ha_close']].max(axis=1)
        df['ha_low'] = df[['low', 'ha_open', 'ha_close']].min(axis=1)
        df['momentum_5'] = df['close'] - df['close'].shift(5)
        df['momentum_10'] = df['close'] - df['close'].shift(10)
        df['price_position'] = (df['close'] - df['close'].rolling(50).min()) / (df['close'].rolling(50).max() - df['close'].rolling(50).min())
        df['volume_ratio'] = df['volume'] / df['volume'].rolling(20).mean()
        df['volume_ratio'] = df['volume_ratio'].fillna(1.0).replace([np.inf, -np.inf], 1.0)
        df['trend_strength'] = abs(df['ema_10'] - df['ema_20']) / df['atr']

        # Calculate Bollinger Bands
        try:
            from talib import BBANDS
            df['bb_upper'], df['bb_middle'], df['bb_lower'] = BBANDS(df['close'], timeperiod=20)
        except ImportError:
            rolling_mean = df['close'].rolling(window=20)
            rolling_std = df['close'].rolling(window=20).std()
            df['bb_middle'] = rolling_mean.mean()
            df['bb_upper'] = df['bb_middle'] + (rolling_std * 2)
            df['bb_lower'] = df['bb_middle'] - (rolling_std * 2)

        df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / df['bb_middle']

        # Select features
        feature_cols = ['ha_close', 'ha_open', 'ha_high', 'ha_low', 'ema_10', 'ema_20', 'ema_200',
                       'macd', 'macd_signal', 'adx', 'sar', 'atr', 'volatility', 'bb_upper', 'bb_middle',
                       'bb_lower', 'bb_width', 'rsi', 'momentum_5', 'momentum_10', 'volume_ratio',
                       'price_position', 'trend_strength', 'returns', 'log_returns']

        features = df[feature_cols].copy()
        features = features.dropna()
        features = features.fillna(0)
        features = features.replace([np.inf, -np.inf], 0)

        # Winsorizing
        for col in features.columns:
            if features[col].dtype in ['float64', 'float32']:
                lower = features[col].quantile(0.01)
                upper = features[col].quantile(0.99)
                features[col] = features[col].clip(lower, upper)

        # Scale features
        if scaler is not None:
            features_scaled = scaler.transform(features)
        else:
            features_scaled = features.values

        # Make predictions
        proba = model.predict_proba(features_scaled)
        if proba.shape[1] > 2:
            confidence = proba[:, 2] - proba[:, 0]
        else:
            confidence = proba[:, 1] - 0.5

        confidence = (confidence + 1) / 2
        confidence = np.clip(confidence, 0, 1)
        ml_predictions = pd.Series(confidence, index=features.index, name='ml_confidence')

        print(f"ML predictions ready: {len(ml_predictions)} predictions")

        # Now test signal generation
        signals = []
        ml_threshold_min = 0.25

        for i in range(len(data_prepared)):
            if i < 20:  # Skip first 20 rows
                signals.append(0)
                continue

            current_row = data_prepared.iloc[i]
            ml_conf = ml_predictions.iloc[i] if i < len(ml_predictions) else 0.5

            if ml_conf < ml_threshold_min:
                signals.append(0)
                continue

            # Trend filter
            ha_close = current_row.get('ha_close', current_row['close'])
            ha_open = current_row.get('ha_open', current_row['open'])
            trend_bullish = ha_close > ha_open
            trend_bearish = ha_close < ha_open

            # RSI filter
            rsi = current_row.get('rsi', 50)
            rsi_ok_buy = rsi < 85
            rsi_ok_sell = rsi > 15

            # Generate signals
            if trend_bullish and rsi_ok_buy and ml_conf >= ml_threshold_min:
                signals.append(1)
            elif trend_bearish and rsi_ok_sell and ml_conf >= ml_threshold_min:
                signals.append(-1)
            else:
                signals.append(0)

        signals_series = pd.Series(signals, index=data_prepared.index)
        buy_signals = (signals_series == 1).sum()
        sell_signals = (signals_series == -1).sum()

        print(f"Signal generation results:")
        print(f"  Total signals checked: {len(signals)}")
        print(f"  Buy signals: {buy_signals}")
        print(f"  Sell signals: {sell_signals}")
        print(f"  Total signals: {buy_signals + sell_signals}")

        # Check some examples
        signal_indices = signals_series[signals_series != 0].index[:5]
        print(f"\nFirst 5 signal examples:")
        for idx in signal_indices:
            i = data_prepared.index.get_loc(idx)
            row = data_prepared.iloc[i]
            ml_conf = ml_predictions.iloc[i] if i < len(ml_predictions) else 0.5
            signal = signals_series.iloc[i]
            print(f"  Index {i}: ML={ml_conf:.3f}, HA_close={row.get('ha_close', row['close']):.5f}, HA_open={row.get('ha_open', row['open']):.5f}, RSI={row.get('rsi', 50):.2f}, Signal={signal}")

        return buy_signals + sell_signals > 0

    except Exception as e:
        print(f"ERROR in test: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = asyncio.run(test_signal_generation())
    sys.exit(0 if success else 1)