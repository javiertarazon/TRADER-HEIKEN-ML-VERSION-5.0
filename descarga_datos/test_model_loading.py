#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test script to verify ML model loading for EURUSD
"""

import os
import sys
import joblib

def test_model_loading():
    """Test if ML model loads correctly"""
    try:
        # Path to models directory
        models_dir = os.path.join(os.path.dirname(__file__), 'models', 'EURUSD')
        print(f"Models directory: {models_dir}")

        if not os.path.exists(models_dir):
            print("ERROR: Models directory does not exist!")
            return False

        # List model files
        model_files = [f for f in os.listdir(models_dir) if f.startswith('RandomForest_') and f.endswith('.joblib')]
        print(f"Found model files: {model_files}")

        if not model_files:
            print("ERROR: No RandomForest model files found!")
            return False

        # Load latest model
        latest_model = sorted(model_files)[-1]
        model_path = os.path.join(models_dir, latest_model)
        print(f"Loading model: {model_path}")

        model_data = joblib.load(model_path)
        model = model_data['model'] if isinstance(model_data, dict) else model_data

        print(f"SUCCESS: Model loaded successfully. Type: {type(model)}")

        # Check if scaler exists
        scaler = None
        if isinstance(model_data, dict) and 'scaler' in model_data:
            scaler = model_data['scaler']
            print("SUCCESS: Scaler found in model data")
        else:
            print("WARNING: No scaler in model data")

        return True

    except Exception as e:
        print(f"ERROR loading model: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_model_loading()
    sys.exit(0 if success else 1)