#!/usr/bin/env python3
"""
Quick test script to verify all models load correctly
"""

import joblib
import pandas as pd
import numpy as np
import os

def test_model_loading():
    """Test if all model files can be loaded successfully"""
    print("🧪 TESTING MODEL LOADING")
    print("=" * 50)
    
    # List of model files to test
    model_files = [
        'models/scaler.pkl',
        'models/best_model.pkl', 
        'models/final_optimized_model.pkl',
        'models/random_forest_model.pkl',
        'models/logistic_regression_model.pkl',
        'models/decision_tree_model.pkl',
        'models/svm_model.pkl'
    ]
    
    success_count = 0
    
    for model_file in model_files:
        try:
            if os.path.exists(model_file):
                model = joblib.load(model_file)
                print(f"✅ {model_file} - LOADED SUCCESSFULLY")
                print(f"   Type: {type(model).__name__}")
                success_count += 1
            else:
                print(f"❌ {model_file} - FILE NOT FOUND")
        except Exception as e:
            print(f"❌ {model_file} - ERROR: {e}")
    
    print(f"\n📊 RESULTS: {success_count}/{len(model_files)} models loaded successfully")
    return success_count == len(model_files)

def test_data_loading():
    """Test if data files can be loaded successfully"""
    print("\n🗃️  TESTING DATA LOADING")
    print("=" * 50)
    
    data_files = [
        'data/heart_disease.csv',
        'data/heart_disease_preprocessed.csv',
        'data/heart_disease_selected_features.csv'
    ]
    
    success_count = 0
    
    for data_file in data_files:
        try:
            if os.path.exists(data_file):
                df = pd.read_csv(data_file)
                print(f"✅ {data_file} - LOADED SUCCESSFULLY")
                print(f"   Shape: {df.shape}")
                success_count += 1
            else:
                print(f"❌ {data_file} - FILE NOT FOUND")
        except Exception as e:
            print(f"❌ {data_file} - ERROR: {e}")
    
    print(f"\n📊 RESULTS: {success_count}/{len(data_files)} data files loaded successfully")
    return success_count == len(data_files)

def test_prediction():
    """Test if prediction works with sample data"""
    print("\n🔮 TESTING PREDICTION FUNCTIONALITY")
    print("=" * 50)
    
    try:
        # Load model and scaler
        model = joblib.load('models/final_optimized_model.pkl')
        scaler = joblib.load('models/scaler.pkl')
        
        # Create sample input data (13 features)
        sample_data = np.array([[63, 1, 3, 145, 233, 1, 0, 150, 0, 2.3, 0, 0, 1]])
        
        # Scale the data
        sample_scaled = scaler.transform(sample_data)
        
        # Make prediction
        prediction = model.predict(sample_scaled)
        probability = model.predict_proba(sample_scaled)
        
        print(f"✅ PREDICTION SUCCESSFUL")
        print(f"   Sample input shape: {sample_data.shape}")
        print(f"   Scaled input shape: {sample_scaled.shape}")
        print(f"   Prediction: {prediction[0]} ({'Heart Disease' if prediction[0] == 1 else 'No Heart Disease'})")
        print(f"   Probability: {probability[0]}")
        
        return True
        
    except Exception as e:
        print(f"❌ PREDICTION FAILED: {e}")
        return False

def main():
    """Run all tests"""
    print("🚀 COMPREHENSIVE MODEL & DATA TESTING")
    print("=" * 60)
    
    # Change to project directory
    os.chdir('.')
    
    # Run tests
    models_ok = test_model_loading()
    data_ok = test_data_loading()
    prediction_ok = test_prediction()
    
    # Final result
    print("\n" + "=" * 60)
    print("🏁 FINAL TEST RESULTS")
    print("=" * 60)
    
    if models_ok and data_ok and prediction_ok:
        print("🎉 ALL TESTS PASSED! ✨")
        print("✅ Models loaded successfully")
        print("✅ Data loaded successfully") 
        print("✅ Prediction working correctly")
        print("\n🚀 Your Streamlit app should work perfectly!")
    else:
        print("❌ SOME TESTS FAILED")
        if not models_ok:
            print("❌ Model loading issues")
        if not data_ok:
            print("❌ Data loading issues")
        if not prediction_ok:
            print("❌ Prediction issues")
        print("\n🔧 Please check the issues above")

if __name__ == "__main__":
    main()
