#!/usr/bin/env python3
"""
Quick training script to generate models for the Streamlit app
This script runs the essential parts of the machine learning pipeline
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

def create_directories():
    """Create necessary directories if they don't exist"""
    directories = ['models', 'results', 'data']
    for directory in directories:
        if not os.path.exists(directory):
            os.makedirs(directory)
            print(f"Created directory: {directory}")

def load_and_preprocess_data():
    """Load and preprocess the heart disease dataset"""
    print("Loading and preprocessing data...")
    
    # Define column names for the Heart Disease UCI dataset
    column_names = [
        'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 
        'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target'
    ]
    
    # Load data
    df = pd.read_csv('data/heart_disease.csv', names=column_names, na_values='?')
    
    # Handle missing values
    df = df.dropna()
    
    # Convert target to binary (0: no disease, 1: disease)
    df['target'] = (df['target'] > 0).astype(int)
    
    print(f"Dataset shape after preprocessing: {df.shape}")
    print(f"Target distribution: {df['target'].value_counts().to_dict()}")
    
    return df

def train_models(df):
    """Train multiple machine learning models"""
    print("Training machine learning models...")
    
    # Separate features and target
    X = df.drop('target', axis=1)
    y = df['target']
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Scale the features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Save the scaler
    joblib.dump(scaler, 'models/scaler.pkl')
    print("Scaler saved.")
    
    # Define models to train
    models = {
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'Decision Tree': DecisionTreeClassifier(random_state=42),
        'SVM': SVC(random_state=42, probability=True)
    }
    
    best_model = None
    best_score = 0
    best_name = ""
    
    results = []
    
    for name, model in models.items():
        print(f"Training {name}...")
        
        # Train the model
        model.fit(X_train_scaled, y_train)
        
        # Make predictions
        y_pred = model.predict(X_test_scaled)
        
        # Calculate accuracy
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"{name} Accuracy: {accuracy:.4f}")
        
        # Save individual model
        model_filename = f"models/{name.lower().replace(' ', '_')}_model.pkl"
        joblib.dump(model, model_filename)
        
        results.append({
            'Model': name,
            'Accuracy': accuracy,
            'Filename': model_filename
        })
        
        # Track best model
        if accuracy > best_score:
            best_score = accuracy
            best_model = model
            best_name = name
    
    # Save best model
    joblib.dump(best_model, 'models/best_model.pkl')
    
    # Save optimized model (same as best for now)
    joblib.dump(best_model, 'models/final_optimized_model.pkl')
    
    print(f"\nBest model: {best_name} with accuracy: {best_score:.4f}")
    print("All models saved successfully!")
    
    # Save results
    results_df = pd.DataFrame(results)
    results_df.to_csv('results/model_performance.csv', index=False)
    
    return best_model, best_name, best_score

def create_sample_data():
    """Create sample preprocessed data files"""
    print("Creating sample data files...")
    
    # Load the original data
    df = load_and_preprocess_data()
    
    # Save preprocessed data
    df.to_csv('data/heart_disease_preprocessed.csv', index=False)
    
    # Save selected features (top 8 features based on correlation)
    correlation_with_target = df.corr()['target'].abs().sort_values(ascending=False)
    top_features = correlation_with_target.drop('target').head(8).index.tolist()
    
    df_selected = df[top_features + ['target']]
    df_selected.to_csv('data/heart_disease_selected_features.csv', index=False)
    
    print(f"Selected features: {top_features}")
    print("Sample data files created.")

def main():
    """Main function to run the quick training pipeline"""
    print("="*60)
    print("QUICK TRAINING SCRIPT FOR HEART DISEASE PREDICTION")
    print("="*60)
    
    # Create directories
    create_directories()
    
    # Check if data file exists
    if not os.path.exists('data/heart_disease.csv'):
        print("Error: heart_disease.csv not found in data directory!")
        print("Please make sure the dataset is downloaded and available.")
        return
    
    try:
        # Load and preprocess data
        df = load_and_preprocess_data()
        
        # Create sample data files
        create_sample_data()
        
        # Train models
        best_model, best_name, best_score = train_models(df)
        
        print("\n" + "="*60)
        print("TRAINING COMPLETED SUCCESSFULLY!")
        print("="*60)
        print(f"Best Model: {best_name}")
        print(f"Best Accuracy: {best_score:.4f}")
        print("\nFiles created:")
        print("- models/scaler.pkl")
        print("- models/best_model.pkl")
        print("- models/final_optimized_model.pkl")
        print("- models/random_forest_model.pkl")
        print("- models/logistic_regression_model.pkl")
        print("- models/decision_tree_model.pkl")
        print("- models/svm_model.pkl")
        print("- data/heart_disease_preprocessed.csv")
        print("- data/heart_disease_selected_features.csv")
        print("- results/model_performance.csv")
        print("\nYou can now run the Streamlit app successfully!")
        
    except Exception as e:
        print(f"Error occurred: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
