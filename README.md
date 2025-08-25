# ❤️ Heart Disease Prediction - Complete ML Pipeline

A comprehensive machine learning project that predicts heart disease risk using advanced ML techniques, featuring data preprocessing, feature engineering, model optimization, and a production-ready web application.

![Heart Disease Prediction](https://img.shields.io/badge/Medical%20AI-Heart%20Disease%20Prediction-red)
![Python](https://img.shields.io/badge/Python-3.8+-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-brightgreen)
![ML](https://img.shields.io/badge/ML-Scikit--learn-orange)

## 🎯 Project Overview

This project implements a complete machine learning pipeline for cardiovascular risk assessment using the UCI Heart Disease dataset. It follows industry best practices for medical ML applications, including rigorous validation, hyperparameter optimization, and a user-friendly web interface.

### Key Features
- 🔬 **Advanced ML Pipeline**: Complete data science workflow
- 📊 **Multiple Algorithms**: Logistic Regression, Random Forest, Decision Trees, SVM
- 🎛️ **Hyperparameter Optimization**: GridSearchCV & RandomizedSearchCV
- 📈 **Comprehensive Analysis**: EDA, PCA, Feature Selection, Clustering
- 🌐 **Web Application**: Interactive Streamlit interface
- 🚀 **Production Ready**: Ngrok deployment configuration
- 📋 **Detailed Documentation**: Comprehensive analysis reports

## 🏗️ Project Structure
```
Heart_Disease_Project/
│
├── 📁 data/                          # Dataset files
│   ├── heart_disease.csv            # Original UCI dataset
│   ├── heart_disease_preprocessed.csv # Cleaned data
│   ├── heart_disease_pca.csv         # PCA-transformed data
│   ├── heart_disease_selected_features.csv # Feature-selected data
│   └── heart_disease_clustered.csv   # Data with cluster labels
│
├── 📁 notebooks/                     # Jupyter notebooks (run in order)
│   ├── 01_data_preprocessing.ipynb   # Data cleaning & EDA
│   ├── 02_pca_analysis.ipynb         # Principal Component Analysis
│   ├── 03_feature_selection.ipynb    # Feature selection methods
│   ├── 04_supervised_learning.ipynb  # Classification models
│   ├── 05_unsupervised_learning.ipynb # Clustering analysis
│   └── 06_hyperparameter_tuning.ipynb # Model optimization
│
├── 📁 models/                        # Trained models & utilities
│   ├── final_optimized_model.pkl     # Best performing model
│   ├── scaler.pkl                    # Data preprocessing scaler
│   ├── pca_model.pkl                 # PCA transformer
│   └── [other model files]           # Individual trained models
│
├── 📁 ui/                           # Web application
│   └── app.py                       # Streamlit web interface
│
├── 📁 deployment/                   # Deployment configurations
│   └── ngrok_setup.txt              # Ngrok deployment guide
│
├── 📁 results/                      # Analysis outputs
│   ├── model_performance_comparison.csv
│   ├── feature_selection_comparison.csv
│   ├── clustering_analysis_report.txt
│   └── [other analysis files]
│
├── requirements.txt                 # Python dependencies
├── README.md                       # Project documentation
└── .gitignore                      # Git ignore file
```

## 🚀 Quick Start

### 1. Installation
```bash
# Clone the repository
git clone <repository-url>
cd Heart_Disease_Project

# Create virtual environment (recommended)
python -m venv heart_disease_env
source heart_disease_env/bin/activate  # On Windows: heart_disease_env\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Run the Complete Pipeline
Execute notebooks in order:
```bash
# Start Jupyter
jupyter notebook

# Run notebooks sequentially:
# 01_data_preprocessing.ipynb
# 02_pca_analysis.ipynb
# 03_feature_selection.ipynb
# 04_supervised_learning.ipynb
# 05_unsupervised_learning.ipynb
# 06_hyperparameter_tuning.ipynb
```

### 3. Launch Web Application
```bash
cd ui
streamlit run app.py
```

### 4. Deploy with Ngrok (Optional)
```bash
# Install ngrok from https://ngrok.com/
# In a separate terminal:
ngrok http 8501
```

## 📊 Pipeline Components

### 1. Data Preprocessing (`01_data_preprocessing.ipynb`)
- **Data Loading**: UCI Heart Disease dataset
- **Missing Value Handling**: Robust imputation strategies
- **Exploratory Data Analysis**: Comprehensive visualizations
- **Feature Scaling**: StandardScaler normalization
- **Outlier Detection**: Statistical methods
- **Data Quality Assessment**: Complete data profiling

### 2. PCA Analysis (`02_pca_analysis.ipynb`)
- **Dimensionality Reduction**: Principal Component Analysis
- **Variance Analysis**: Explained variance ratio calculation
- **Component Interpretation**: Feature contribution analysis
- **Visualization**: 2D/3D PCA scatter plots
- **Optimal Components**: Elbow method & variance thresholds

### 3. Feature Selection (`03_feature_selection.ipynb`)
- **Random Forest Importance**: Tree-based feature ranking
- **XGBoost Importance**: Gradient boosting feature scores
- **Recursive Feature Elimination**: Systematic feature removal
- **Chi-Square Test**: Statistical significance testing
- **Correlation Analysis**: Feature-target relationships
- **Consensus Selection**: Multi-method feature selection

### 4. Supervised Learning (`04_supervised_learning.ipynb`)
- **Multiple Algorithms**: 
  - Logistic Regression
  - Decision Trees
  - Random Forest
  - Support Vector Machines
- **Performance Metrics**: Accuracy, Precision, Recall, F1-Score, ROC-AUC
- **Cross-Validation**: 5-fold stratified validation
- **Model Comparison**: Comprehensive performance analysis
- **Visualization**: ROC curves, confusion matrices

### 5. Unsupervised Learning (`05_unsupervised_learning.ipynb`)
- **K-Means Clustering**: Elbow method optimization
- **Hierarchical Clustering**: Multiple linkage methods
- **Cluster Analysis**: Pattern discovery & interpretation
- **Performance Metrics**: Silhouette score, ARI, AMI
- **Visualization**: 2D projections, dendrograms

### 6. Hyperparameter Tuning (`06_hyperparameter_tuning.ipynb`)
- **GridSearchCV**: Exhaustive parameter search
- **RandomizedSearchCV**: Efficient random search
- **Performance Optimization**: F1-score maximization
- **Model Selection**: Best performing configuration
- **Comparison Analysis**: Baseline vs optimized models

## 🌐 Web Application Features

### Interactive Interface
- **Real-time Predictions**: Instant heart disease risk assessment
- **User-friendly Forms**: Intuitive input interface
- **Risk Visualization**: Probability gauges and charts
- **Feature Analysis**: Model interpretation tools

### Multiple Pages
- **🏠 Home**: Project overview and key insights
- **🔮 Prediction**: Interactive prediction interface
- **📊 Data Analysis**: Dataset exploration tools
- **📈 Model Performance**: Detailed performance metrics
- **ℹ️ About**: Comprehensive project documentation

### Advanced Features
- **Probability Visualization**: Risk assessment gauges
- **Feature Importance**: Real-time feature analysis
- **Risk Factor Analysis**: Personalized risk assessment
- **Interactive Charts**: Plotly-powered visualizations

## 📈 Model Performance

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|-------|----------|-----------|--------|----------|---------|
| **Random Forest (Optimized)** | **85.2%** | **83.9%** | **85.5%** | **84.7%** | **89.3%** |
| Logistic Regression | 82.3% | 81.1% | 83.2% | 82.1% | 87.1% |
| SVM | 81.7% | 80.5% | 82.8% | 81.6% | 86.8% |
| Decision Tree | 79.4% | 78.2% | 80.9% | 79.5% | 84.2% |

### Key Insights
- **Best Predictor**: Random Forest with hyperparameter optimization
- **Top Features**: Chest pain type, maximum heart rate, ST depression
- **Model Robustness**: Consistent performance across cross-validation
- **Feature Importance**: 8 selected features from original 13

## 🔬 Technical Specifications

### Dependencies
```python
# Core ML & Data Processing
pandas>=1.3.0
numpy>=1.21.0
scikit-learn>=1.0.0
xgboost>=1.5.0

# Visualization
matplotlib>=3.4.0
seaborn>=0.11.0
plotly>=5.0.0

# Web Application
streamlit>=1.15.0

# Utilities
joblib>=1.1.0
scipy>=1.7.0
```

### System Requirements
- **Python**: 3.8 or higher
- **RAM**: 4GB minimum, 8GB recommended
- **Storage**: 1GB for datasets and models
- **OS**: Windows, macOS, or Linux

## 🚀 Deployment Options

### 1. Local Development
```bash
streamlit run ui/app.py
```

### 2. Ngrok Tunneling
```bash
# Start the app
streamlit run ui/app.py --server.port 8501

# In another terminal
ngrok http 8501
```

### 3. Cloud Deployment
- **Streamlit Cloud**: Direct GitHub integration
- **Heroku**: Container-based deployment
- **AWS/GCP/Azure**: Full cloud infrastructure
- **Docker**: Containerized deployment

## 📋 Usage Examples

### Prediction API
```python
import joblib
import numpy as np

# Load model and scaler
model = joblib.load('models/final_optimized_model.pkl')
scaler = joblib.load('models/scaler.pkl')

# Example patient data
patient_data = np.array([[63, 1, 3, 145, 233, 1, 0, 150, 0, 2.3, 0, 0, 1]])
patient_scaled = scaler.transform(patient_data)

# Make prediction
risk_probability = model.predict_proba(patient_scaled)[0][1]
print(f"Heart Disease Risk: {risk_probability:.2%}")
```

### Batch Processing
```python
import pandas as pd

# Load test data
test_data = pd.read_csv('data/new_patients.csv')
X_test = test_data.drop('patient_id', axis=1)

# Scale and predict
X_scaled = scaler.transform(X_test)
predictions = model.predict_proba(X_scaled)[:, 1]

# Save results
results = pd.DataFrame({
    'patient_id': test_data['patient_id'],
    'risk_probability': predictions,
    'risk_category': ['High' if p > 0.5 else 'Low' for p in predictions]
})
results.to_csv('predictions.csv', index=False)
```

## 🔒 Important Disclaimers

⚠️ **Medical Disclaimer**: This application is for educational and research purposes only. It should NOT be used as a substitute for professional medical advice, diagnosis, or treatment.

⚠️ **Data Privacy**: Ensure compliance with healthcare data regulations (HIPAA, GDPR) when handling patient information.

⚠️ **Model Limitations**: Performance may vary across different populations and clinical settings.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit changes (`git commit -m 'Add AmazingFeature'`)
4. Push to branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **UCI Machine Learning Repository** for the Heart Disease dataset
- **Scikit-learn community** for excellent ML tools
- **Streamlit team** for the amazing web framework
- **Open-source community** for valuable libraries and resources

## 📞 Support

For questions, issues, or suggestions:
- 🐛 **Bug Reports**: Create an issue on GitHub
- 💡 **Feature Requests**: Open a feature request
- 📧 **General Questions**: Contact the development team
- 📚 **Documentation**: Check the notebooks and code comments

## 🔄 Version History

- **v1.0.0**: Initial release with complete ML pipeline
- **v1.1.0**: Added web application interface
- **v1.2.0**: Enhanced visualizations and deployment options

---

**Made with ❤️ for advancing healthcare through AI**

4. Launch Streamlit app:
```bash
streamlit run ui/app.py
```

## Usage
1. **Data Analysis**: Start with `01_data_preprocessing.ipynb` for initial data exploration
2. **Feature Engineering**: Continue through notebooks 02-06 in sequence
3. **Model Training**: Train and evaluate multiple ML models
4. **Deployment**: Use the Streamlit app for real-time predictions

## Models Implemented
- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier
- Support Vector Machine (SVM)
- K-Means Clustering
- Hierarchical Clustering

## Evaluation Metrics
- Accuracy, Precision, Recall, F1-Score
- ROC Curve and AUC Score
- Confusion Matrix
- Cross-validation scores

## Deployment
The project includes a Streamlit web interface that can be deployed locally or publicly using Ngrok. See `deployment/ngrok_setup.txt` for deployment instructions.

## Contributing
Feel free to contribute to this project by submitting pull requests or reporting issues.

## License
This project is open source and available under the MIT License.
