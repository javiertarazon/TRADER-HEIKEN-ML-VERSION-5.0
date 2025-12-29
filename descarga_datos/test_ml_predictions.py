#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test script to check ML predictions on 2025 data
"""

import os
import sys
import pandas as pd
import numpy as np

import asyncio

async def test_ml_predictions():
    """Test ML predictions on 2025 EURUSD data"""
    try:
        import os
        import sys
        import pandas as pd
        import numpy as np
        import joblib

        # Import required modules
        sys.path.append(os.path.dirname(__file__))
        from strategies.ultra_detailed_heikin_ashi_ml_strategy import UltraDetailedHeikinAshiMLStrategy
        from utils.storage import ensure_data_availability
        from config.config_loader import load_config_from_yaml

        # Load config
        config = load_config_from_yaml()

        # Load data
        data = await ensure_data_availability('EURUSD', 'M15', '2025-01-01', '2025-12-31', config)

        if data is None or len(data) == 0:
            print("ERROR: No data loaded for 2025")
            return False

        print(f"Loaded {len(data)} rows of EURUSD M15 data for 2025")

        # Create strategy instance
        strategy = UltraDetailedHeikinAshiMLStrategy(
            config={'symbol': 'EURUSD', 'timeframe': 'M15'},
            initial_balance=1000
        )

        # Prepare data (calculate indicators)
        data_prepared = strategy._prepare_data(data.copy())
        print(f"Data prepared with {len(data_prepared)} rows")

        # Load model directly using the same logic as strategy.load_model
        import os
        import joblib

        # Convert symbol to directory name
        symbol_dir = 'EURUSD'
        models_dir = os.path.join(os.path.dirname(__file__), 'models', symbol_dir)
        model_files = [f for f in os.listdir(models_dir) if f.startswith('RandomForest_') and f.endswith('.joblib')]

        if not model_files:
            print("ERROR: No model files found")
            return False

        # Load latest model
        latest_model = sorted(model_files)[-1]
        model_path = os.path.join(models_dir, latest_model)
        print(f"Loading model: {latest_model}")

        model_data = joblib.load(model_path)
        model = model_data['model'] if isinstance(model_data, dict) else model_data
        scaler = model_data['scaler'] if isinstance(model_data, dict) and 'scaler' in model_data else None

        print("Model loaded successfully")

# Prepare features using the same logic as strategy
        from indicators.technical_indicators import TechnicalIndicators
        import numpy as np

        indicator = TechnicalIndicators(config)
        df = data_prepared.copy()

        # Calculate all indicators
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
            # Fallback implementation
            rolling_mean = df['close'].rolling(window=20)
            rolling_std = df['close'].rolling(window=20).std()
            df['bb_middle'] = rolling_mean.mean()
            df['bb_upper'] = df['bb_middle'] + (rolling_std * 2)
            df['bb_lower'] = df['bb_middle'] - (rolling_std * 2)

        df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / df['bb_middle']

        # Select features in exact order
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

        print(f"Features prepared: {features.shape}")

        # Scale features
        if scaler is not None:
            try:
                features_scaled = scaler.transform(features)
                print("Features scaled successfully")
            except Exception as e:
                print(f"Scaler error: {e}")
                return False
        else:
            print("No scaler available, using unscaled features")
            features_scaled = features.values

        # Make predictions
        try:
            proba = model.predict_proba(features_scaled)
            print(f"Predictions shape: {proba.shape}")

            # Convert to confidence
            if proba.shape[1] > 2:
                confidence = proba[:, 2] - proba[:, 0]
            else:
                confidence = proba[:, 1] - 0.5

            confidence = (confidence + 1) / 2
            confidence = np.clip(confidence, 0, 1)

            ml_predictions = pd.Series(confidence, index=features.index, name='ml_confidence')

            print(f"ML predictions range: {ml_predictions.min():.3f} - {ml_predictions.max():.3f}")
            print(f"ML predictions mean: {ml_predictions.mean():.3f}")
            print(f"ML predictions std: {ml_predictions.std():.3f}")

            # Check distribution
            bins = np.linspace(0, 1, 11)
            hist, _ = np.histogram(ml_predictions, bins=bins)
            print("ML confidence distribution:")
            for i in range(len(bins)-1):
                print(".3f")

            # Check how many predictions meet threshold
            threshold = 0.25
            above_threshold = (ml_predictions >= threshold).sum()
            print(f"Predictions >= {threshold}: {above_threshold}/{len(ml_predictions)} ({above_threshold/len(ml_predictions)*100:.1f}%)")

            return True

        except Exception as e:
            print(f"ERROR making predictions: {e}")
            import traceback
            traceback.print_exc()
            return False

        except Exception as e:
            print(f"ERROR getting ML predictions: {e}")
            import traceback
            traceback.print_exc()
            return False

    except Exception as e:
        print(f"ERROR in test: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = asyncio.run(test_ml_predictions())
    sys.exit(0 if success else 1)