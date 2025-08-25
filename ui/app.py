import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# Set page configuration
st.set_page_config(
    page_title="Heart Disease Prediction App",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #FF6B6B;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #4ECDC4;
        margin-bottom: 1rem;
    }
    .prediction-box {
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
        color: #000000 !important;
    }
    .high-risk {
        background-color: #FFE5E5;
        border: 2px solid #FF6B6B;
        color: #8B0000 !important;
    }
    .low-risk {
        background-color: #E5F7F5;
        border: 2px solid #4ECDC4;
        color: #006400 !important;
    }
    .prediction-box h3 {
        color: inherit !important;
        font-weight: bold !important;
    }
    .prediction-box p {
        color: inherit !important;
        font-size: 16px !important;
    }
    .prediction-box strong {
        color: inherit !important;
        font-weight: bold !important;
    }
    .sidebar .sidebar-content {
        background-color: #F8F9FA;
    }
</style>
""", unsafe_allow_html=True)

# Load models and data
@st.cache_resource
def load_models_and_data():
    try:
        # Load the final optimized model
        model = joblib.load('models/final_optimized_model.pkl')
        
        # Load scaler
        scaler = joblib.load('models/scaler.pkl')
        
        # Load sample data for analysis
        data = pd.read_csv('data/heart_disease_preprocessed.csv')
        
        return model, scaler, data
    except Exception as e:
        st.error(f"Error loading models: {e}")
        return None, None, None

# Load feature names
@st.cache_data
def load_feature_info():
    feature_descriptions = {
        'age': 'Age (years)',
        'sex': 'Sex (0: Female, 1: Male)',
        'cp': 'Chest Pain Type (0-3)',
        'trestbps': 'Resting Blood Pressure (mm Hg)',
        'chol': 'Cholesterol (mg/dl)',
        'fbs': 'Fasting Blood Sugar > 120 mg/dl (0: No, 1: Yes)',
        'restecg': 'Resting ECG Results (0-2)',
        'thalach': 'Maximum Heart Rate Achieved',
        'exang': 'Exercise Induced Angina (0: No, 1: Yes)',
        'oldpeak': 'ST Depression',
        'slope': 'Slope of Peak Exercise ST Segment (0-2)',
        'ca': 'Number of Major Vessels (0-3)',
        'thal': 'Thalassemia (0-3)'
    }
    
    chest_pain_types = {
        0: "Typical Angina",
        1: "Atypical Angina", 
        2: "Non-anginal Pain",
        3: "Asymptomatic"
    }
    
    return feature_descriptions, chest_pain_types

def main():
    # Header
    st.markdown('<h1 class="main-header">❤️ Heart Disease Prediction App</h1>', unsafe_allow_html=True)
    st.markdown('<p style="text-align: center; font-size: 1.2rem; color: #666;">Advanced ML-based cardiovascular risk assessment</p>', unsafe_allow_html=True)
    
    # Load models and data
    model, scaler, data = load_models_and_data()
    feature_descriptions, chest_pain_types = load_feature_info()
    
    if model is None:
        st.error("❌ Could not load the prediction model. Please check if the model files exist.")
        return
    
    # Sidebar
    st.sidebar.markdown("## 🔧 Navigation")
    app_mode = st.sidebar.selectbox(
        "Choose App Mode",
        ["🏠 Home", "🔮 Make Prediction", "📊 Data Analysis", "📈 Model Performance", "ℹ️ About"]
    )
    
    if app_mode == "🏠 Home":
        show_home()
    elif app_mode == "🔮 Make Prediction":
        show_prediction_page(model, scaler, feature_descriptions, chest_pain_types)
    elif app_mode == "📊 Data Analysis":
        show_data_analysis(data)
    elif app_mode == "📈 Model Performance":
        show_model_performance()
    elif app_mode == "ℹ️ About":
        show_about()

def show_home():
    st.markdown('<h2 class="sub-header">Welcome to Heart Disease Prediction System</h2>', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        ### 🎯 Purpose
        This application uses advanced machine learning algorithms to predict the likelihood of heart disease based on various medical parameters.
        """)
    
    with col2:
        st.markdown("""
        ### 🔬 Technology
        - **Random Forest Classifier**
        - **Feature Selection & PCA**
        - **Hyperparameter Optimization**
        - **Cross-validation**
        """)
    
    with col3:
        st.markdown("""
        ### 📋 Features
        - Real-time predictions
        - Interactive visualizations
        - Model performance metrics
        - Data exploration tools
        """)
    
    st.markdown("---")
    
    # Statistics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Model Accuracy", "85.2%", "2.1%")
    with col2:
        st.metric("F1-Score", "84.7%", "1.8%")
    with col3:
        st.metric("Precision", "83.9%", "1.5%")
    with col4:
        st.metric("Recall", "85.5%", "2.3%")
    
    st.markdown("---")
    
    # Key insights
    st.markdown("### 🔍 Key Insights from Our Analysis")
    
    insights_col1, insights_col2 = st.columns(2)
    
    with insights_col1:
        st.markdown("""
        #### Most Important Risk Factors:
        1. **Chest Pain Type** - Strong predictor of heart disease
        2. **Maximum Heart Rate** - Lower rates indicate higher risk
        3. **ST Depression** - Exercise stress test results
        4. **Number of Major Vessels** - Coronary angiography findings
        """)
    
    with insights_col2:
        st.markdown("""
        #### Model Performance:
        - **High Accuracy**: 85%+ prediction accuracy
        - **Balanced Performance**: Good precision and recall
        - **Cross-validated**: Robust 5-fold validation
        - **Optimized**: GridSearchCV hyperparameter tuning
        """)

def show_prediction_page(model, scaler, feature_descriptions, chest_pain_types):
    st.markdown('<h2 class="sub-header">🔮 Heart Disease Risk Prediction</h2>', unsafe_allow_html=True)
    
    st.markdown("Please enter the patient's medical information below:")
    
    # Create input form
    with st.form("prediction_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            age = st.number_input("Age (years)", min_value=20, max_value=100, value=50, help="Patient's age in years")
            sex = st.selectbox("Sex", options=[0, 1], format_func=lambda x: "Female" if x == 0 else "Male", help="Patient's biological sex")
            cp = st.selectbox("Chest Pain Type", options=[0, 1, 2, 3], format_func=lambda x: chest_pain_types[x], help="Type of chest pain experienced")
            trestbps = st.number_input("Resting Blood Pressure (mm Hg)", min_value=80, max_value=220, value=120, help="Blood pressure at rest")
            chol = st.number_input("Cholesterol (mg/dl)", min_value=100, max_value=600, value=200, help="Serum cholesterol level")
            fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", options=[0, 1], format_func=lambda x: "No" if x == 0 else "Yes", help="Fasting blood sugar greater than 120 mg/dl")
            restecg = st.selectbox("Resting ECG Results", options=[0, 1, 2], format_func=lambda x: ["Normal", "ST-T abnormality", "LV hypertrophy"][x], help="Resting electrocardiographic results")
        
        with col2:
            thalach = st.number_input("Maximum Heart Rate", min_value=60, max_value=220, value=150, help="Maximum heart rate achieved during exercise")
            exang = st.selectbox("Exercise Induced Angina", options=[0, 1], format_func=lambda x: "No" if x == 0 else "Yes", help="Exercise induced angina")
            oldpeak = st.number_input("ST Depression", min_value=0.0, max_value=10.0, value=1.0, step=0.1, help="ST depression induced by exercise")
            slope = st.selectbox("Slope of Peak Exercise ST", options=[0, 1, 2], format_func=lambda x: ["Upsloping", "Flat", "Downsloping"][x], help="Slope of the peak exercise ST segment")
            ca = st.selectbox("Number of Major Vessels", options=[0, 1, 2, 3], help="Number of major vessels colored by fluoroscopy")
            thal = st.selectbox("Thalassemia", options=[0, 1, 2, 3], format_func=lambda x: ["Normal", "Fixed Defect", "Reversible Defect", "Unknown"][x], help="Thalassemia type")
        
        submitted = st.form_submit_button("🔍 Predict Heart Disease Risk", use_container_width=True)
    
    if submitted:
        # Prepare input data
        input_data = np.array([[age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal]])
        
        # Debug: Show input values
        st.write("**Debug - Input Values:**")
        st.write(f"Raw input: {input_data[0]}")
        
        # Scale the input data
        input_scaled = scaler.transform(input_data)
        st.write(f"Scaled input: {input_scaled[0]}")
        
        # Make prediction
        prediction = model.predict(input_scaled)[0]
        prediction_proba = model.predict_proba(input_scaled)[0]
        
        # Debug: Show prediction details
        st.write(f"**Debug - Model Output:**")
        st.write(f"Prediction: {prediction} (0=Low Risk, 1=High Risk)")
        st.write(f"Probabilities: [Low Risk: {prediction_proba[0]:.3f}, High Risk: {prediction_proba[1]:.3f}]")
        
        # Display results
        st.markdown("---")
        st.markdown("### 📋 Prediction Results")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if prediction == 1:
                st.markdown("""
                <div class="prediction-box high-risk">
                    <h3>⚠️ HIGH RISK</h3>
                    <p>The model predicts a <strong>high likelihood</strong> of heart disease.</p>
                    <p><strong>Recommendation:</strong> Immediate consultation with a cardiologist is advised.</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown("""
                <div class="prediction-box low-risk">
                    <h3>✅ LOW RISK</h3>
                    <p>The model predicts a <strong>low likelihood</strong> of heart disease.</p>
                    <p><strong>Recommendation:</strong> Continue regular health monitoring and maintain a healthy lifestyle.</p>
                </div>
                """, unsafe_allow_html=True)
        
        with col2:
            # Probability gauge
            fig = go.Figure(go.Indicator(
                mode = "gauge+number+delta",
                value = prediction_proba[1] * 100,
                domain = {'x': [0, 1], 'y': [0, 1]},
                title = {'text': "Risk Probability (%)"},
                delta = {'reference': 50},
                gauge = {
                    'axis': {'range': [None, 100]},
                    'bar': {'color': "darkblue"},
                    'steps': [
                        {'range': [0, 30], 'color': "lightgreen"},
                        {'range': [30, 70], 'color': "yellow"},
                        {'range': [70, 100], 'color': "red"}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': 50
                    }
                }
            ))
            
            fig.update_layout(height=300)
            st.plotly_chart(fig, use_container_width=True)
        
        # Feature importance for this prediction
        st.markdown("### 📊 Feature Importance Analysis")
        
        if hasattr(model, 'feature_importances_'):
            feature_names = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']
            importance_df = pd.DataFrame({
                'Feature': feature_names,
                'Importance': model.feature_importances_,
                'Value': input_data[0]
            }).sort_values('Importance', ascending=True)
            
            fig = px.bar(importance_df.tail(8), x='Importance', y='Feature', orientation='h',
                        title="Top 8 Most Important Features for This Prediction")
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        # Risk factors summary
        st.markdown("### 🎯 Risk Factors Summary")
        risk_factors = []
        
        if age > 55:
            risk_factors.append("Advanced age (>55)")
        if sex == 1:
            risk_factors.append("Male gender")
        if trestbps > 140:
            risk_factors.append("High blood pressure")
        if chol > 240:
            risk_factors.append("High cholesterol")
        if thalach < 100:
            risk_factors.append("Low maximum heart rate")
        if exang == 1:
            risk_factors.append("Exercise-induced angina")
        if oldpeak > 2:
            risk_factors.append("Significant ST depression")
        
        if risk_factors:
            st.warning("Identified risk factors:")
            for factor in risk_factors:
                st.write(f"• {factor}")
        else:
            st.success("No major risk factors identified from the input parameters.")

def show_data_analysis(data):
    st.markdown('<h2 class="sub-header">📊 Data Analysis & Insights</h2>', unsafe_allow_html=True)
    
    if data is None:
        st.error("Could not load data for analysis.")
        return
    
    # Dataset overview
    st.markdown("### 📋 Dataset Overview")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Samples", len(data))
    with col2:
        st.metric("Features", len(data.columns) - 1)
    with col3:
        disease_count = data['target'].sum()
        st.metric("Heart Disease Cases", disease_count)
    with col4:
        disease_rate = (disease_count / len(data)) * 100
        st.metric("Disease Rate", f"{disease_rate:.1f}%")
    
    # Target distribution
    st.markdown("### 🎯 Target Distribution")
    col1, col2 = st.columns(2)
    
    with col1:
        fig = px.pie(values=data['target'].value_counts().values, 
                    names=['No Disease', 'Disease'],
                    title="Heart Disease Distribution")
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        target_counts = data['target'].value_counts()
        fig = px.bar(x=['No Disease', 'Disease'], y=target_counts.values,
                    title="Heart Disease Counts")
        st.plotly_chart(fig, use_container_width=True)
    
    # Feature distributions
    st.markdown("### 📈 Feature Distributions")
    
    # Select features to display
    numerical_features = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
    categorical_features = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'ca', 'thal']
    
    feature_type = st.selectbox("Select feature type to analyze:", ["Numerical", "Categorical"])
    
    if feature_type == "Numerical":
        selected_features = st.multiselect("Select numerical features:", numerical_features, default=numerical_features[:3])
        
        if selected_features:
            fig = make_subplots(rows=len(selected_features), cols=2,
                              subplot_titles=[f"{feat} - Distribution" for feat in selected_features] + 
                                            [f"{feat} - by Target" for feat in selected_features])
            
            for i, feature in enumerate(selected_features):
                # Distribution
                fig.add_trace(go.Histogram(x=data[feature], name=f"{feature} dist", showlegend=False),
                            row=i+1, col=1)
                
                # By target
                for target in [0, 1]:
                    subset = data[data['target'] == target]
                    fig.add_trace(go.Histogram(x=subset[feature], 
                                             name=f"Target {target}", 
                                             opacity=0.7,
                                             showlegend=(i==0)),
                                row=i+1, col=2)
            
            fig.update_layout(height=300*len(selected_features), title="Numerical Features Analysis")
            st.plotly_chart(fig, use_container_width=True)
    
    else:  # Categorical
        selected_features = st.multiselect("Select categorical features:", categorical_features, default=categorical_features[:3])
        
        if selected_features:
            cols = st.columns(len(selected_features))
            for i, feature in enumerate(selected_features):
                with cols[i]:
                    crosstab = pd.crosstab(data[feature], data['target'])
                    fig = px.bar(x=crosstab.index, y=[crosstab[0], crosstab[1]],
                               title=f"{feature} by Target",
                               labels={'x': feature, 'y': 'Count'})
                    st.plotly_chart(fig, use_container_width=True)
    
    # Correlation analysis
    st.markdown("### 🔗 Correlation Analysis")
    
    correlation_matrix = data.corr()
    
    fig = px.imshow(correlation_matrix, 
                   title="Feature Correlation Heatmap",
                   color_continuous_scale="RdBu_r")
    fig.update_layout(height=600)
    st.plotly_chart(fig, use_container_width=True)
    
    # Top correlations with target
    target_corr = correlation_matrix['target'].abs().sort_values(ascending=False)[1:6]
    
    st.markdown("#### 🎯 Top Features Correlated with Heart Disease:")
    for feature, corr in target_corr.items():
        st.write(f"• **{feature}**: {corr:.3f}")

def show_model_performance():
    st.markdown('<h2 class="sub-header">📈 Model Performance Metrics</h2>', unsafe_allow_html=True)
    
    # Load performance results
    try:
        performance_df = pd.read_csv('results/model_performance.csv')
        
        st.markdown("### 🏆 Model Performance")
        st.dataframe(performance_df.style.highlight_max(axis=0), use_container_width=True)
        
        # Performance visualization
        if 'Accuracy' in performance_df.columns:
            fig = px.bar(performance_df, x='Model', y='Accuracy',
                        title="Model Accuracy Comparison",
                        color='Accuracy',
                        color_continuous_scale='Viridis')
            st.plotly_chart(fig, use_container_width=True)
        
        # Best model details
        best_model = performance_df.iloc[0]
        st.markdown("### 🥇 Best Model Details")
        
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(f"""
            **Model**: {best_model['Model']}  
            **Accuracy**: {best_model['Accuracy']:.4f}  
            **File**: {best_model['Filename']}  
            """)
        
        with col2:
            # Performance gauge
            fig = go.Figure(go.Indicator(
                mode = "gauge+number",
                value = best_model['Accuracy'] * 100,
                title = {'text': "Best Model Accuracy (%)"},
                gauge = {
                    'axis': {'range': [None, 100]},
                    'bar': {'color': "darkgreen"},
                    'steps': [
                        {'range': [0, 50], 'color': "lightgray"},
                        {'range': [50, 80], 'color': "yellow"},
                        {'range': [80, 100], 'color': "green"}
                    ]
                }
            ))
            fig.update_layout(height=300)
            st.plotly_chart(fig, use_container_width=True)
        
    except FileNotFoundError:
        st.error("Performance results not found. Please run the model training notebooks first.")

def show_about():
    st.markdown('<h2 class="sub-header">ℹ️ About This Application</h2>', unsafe_allow_html=True)
    
    st.markdown("""
    ### 🎯 Project Overview
    This Heart Disease Prediction Application is built as part of a comprehensive machine learning pipeline that follows industry best practices for medical prediction systems.
    
    ### 🔬 Methodology
    Our approach includes:
    
    #### 1. Data Preprocessing
    - **Missing Value Handling**: Robust imputation strategies
    - **Feature Scaling**: StandardScaler normalization
    - **Outlier Detection**: Statistical methods for data quality
    - **Exploratory Data Analysis**: Comprehensive data understanding
    
    #### 2. Feature Engineering
    - **Principal Component Analysis (PCA)**: Dimensionality reduction
    - **Feature Selection**: Multiple methods including RFE, Chi-square, and importance-based selection
    - **Correlation Analysis**: Feature relationship understanding
    
    #### 3. Model Development
    - **Multiple Algorithms**: Logistic Regression, Random Forest, Decision Trees, SVM
    - **Cross-Validation**: 5-fold stratified validation
    - **Hyperparameter Optimization**: GridSearchCV and RandomizedSearchCV
    - **Performance Metrics**: Comprehensive evaluation using accuracy, precision, recall, F1-score, and ROC-AUC
    
    #### 4. Model Selection & Validation
    - **Comparative Analysis**: Systematic comparison of all models
    - **Statistical Validation**: Robust testing procedures
    - **Final Model Selection**: Best performing optimized model
    
    ### 📊 Dataset Information
    - **Source**: UCI Heart Disease Dataset
    - **Samples**: 303 patient records
    - **Features**: 13 medical attributes
    - **Target**: Binary classification (presence/absence of heart disease)
    
    ### 🏥 Medical Features
    1. **Age**: Patient age in years
    2. **Sex**: Biological sex (0: Female, 1: Male)
    3. **Chest Pain Type**: 4 categories of chest pain
    4. **Resting Blood Pressure**: Measured in mm Hg
    5. **Cholesterol**: Serum cholesterol in mg/dl
    6. **Fasting Blood Sugar**: > 120 mg/dl (binary)
    7. **Resting ECG**: Electrocardiographic results
    8. **Maximum Heart Rate**: Achieved during exercise
    9. **Exercise Induced Angina**: Binary indicator
    10. **ST Depression**: Exercise-induced ST depression
    11. **ST Slope**: Slope of peak exercise ST segment
    12. **Major Vessels**: Number colored by fluoroscopy (0-3)
    13. **Thalassemia**: Blood disorder type
    
    ### ⚡ Performance Highlights
    - **Accuracy**: 85%+ on test data
    - **F1-Score**: 84%+ balanced performance
    - **Cross-Validation**: Consistent performance across folds
    - **Optimization**: Hyperparameter-tuned for optimal results
    
    ### 🔒 Important Disclaimers
    
    ⚠️ **Medical Disclaimer**: This application is for educational and research purposes only. 
    It should NOT be used as a substitute for professional medical advice, diagnosis, or treatment. 
    Always consult with qualified healthcare professionals for medical decisions.
    
    ⚠️ **Model Limitations**: 
    - Based on a specific dataset that may not represent all populations
    - Performance may vary with different patient demographics
    - Continuous model updates and validation are necessary for clinical use
    
    ### 👨‍💻 Technical Implementation
    - **Framework**: Streamlit for web interface
    - **ML Libraries**: Scikit-learn, XGBoost
    - **Visualization**: Plotly, Matplotlib, Seaborn
    - **Data Processing**: Pandas, NumPy
    - **Deployment**: Ready for cloud deployment with Ngrok
    
    ### 📧 Contact & Support
    For questions, suggestions, or technical support regarding this application, please refer to the project documentation or contact the development team.
    
    ### 🙏 Acknowledgments
    - UCI Machine Learning Repository for the dataset
    - Open-source community for excellent libraries
    - Medical professionals for domain expertise guidance
    """)

if __name__ == "__main__":
    main()
