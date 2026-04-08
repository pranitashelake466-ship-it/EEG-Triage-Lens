# utils.py
import numpy as np
import pandas as pd
import pickle
import joblib
from typing import Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

# Global model cache
_model_cache = {}

def load_model(model_path: str):
    """Load model with caching"""
    if model_path not in _model_cache:
        try:
            # Try loading with pickle first
            with open(model_path, 'rb') as f:
                _model_cache[model_path] = pickle.load(f)
        except:
            try:
                # Try loading with joblib
                _model_cache[model_path] = joblib.load(model_path)
            except:
                raise Exception(f"Could not load model from {model_path}")
    return _model_cache[model_path]

def predict_pipeline(input_df: pd.DataFrame) -> Tuple[int, float, str, float, object, object]:
    """
    Main prediction pipeline
    
    Args:
        input_df: DataFrame with features X1-X16
        
    Returns:
        binary_pred: Binary prediction (0 or 1)
        binary_prob: Probability of abnormality
        subtype_pred: Subtype prediction string
        subtype_prob: Probability of predicted subtype
        shap_bin: SHAP values for binary model
        shap_sub: SHAP values for multiclass model
    """
    
    # For demo purposes, using mock predictions
    # Replace this with your actual model loading and prediction logic
    
    # Example of how to use actual models:
    # binary_model = load_model('models/binary_model.pkl')
    # multiclass_model = load_model('models/multiclass_model.pkl')
    # explainer = load_model('models/explainer.pkl')
    
    # Mock predictions (replace with actual model predictions)
    np.random.seed(hash(str(input_df.values.tobytes())) % 2**32)
    
    # Binary classification (risk detection)
    binary_prob = np.random.uniform(0, 1)
    binary_pred = 1 if binary_prob > 0.5 else 0
    
    # Multiclass classification (subtype)
    subtypes = ['Normal', 'Mild Abnormality', 'Moderate Abnormality', 'Severe Abnormality']
    subtype_probs = np.random.dirichlet(np.ones(len(subtypes)))
    subtype_idx = np.argmax(subtype_probs)
    subtype_pred = subtypes[subtype_idx]
    subtype_prob = subtype_probs[subtype_idx]
    
    # Mock SHAP values (replace with actual SHAP explanations)
    class SHAPMock:
        def __init__(self, values):
            self.values = values
    
    # Create mock SHAP values (16 features for binary, 16x4 for multiclass)
    shap_bin = SHAPMock(np.random.randn(1, 16))
    shap_sub = SHAPMock(np.random.randn(1, 16, 4))
    
    return binary_pred, binary_prob, subtype_pred, subtype_prob, shap_bin, shap_sub

def generate_note(probability: float, subtype: str) -> str:
    """Generate clinical note based on prediction"""
    if probability < 0.3:
        return f"✅ LOW RISK: Patient shows normal EEG patterns ({subtype}). Routine follow-up recommended in 6 months."
    elif probability < 0.7:
        return f"📊 MODERATE RISK: EEG shows {subtype} pattern. Clinical correlation advised. Schedule follow-up in 2-4 weeks."
    else:
        return f"⚠️ HIGH RISK: Significant EEG abnormality detected ({subtype}). Immediate neurological consultation recommended. Consider advanced imaging."

def get_feature_names():
    """Return feature names mapping"""
    return {
        'X1': 'Alpha Band Power',
        'X2': 'Beta Band Power',
        'X3': 'Theta Band Power',
        'X4': 'Delta Band Power',
        'X5': 'Gamma Band Power',
        'X6': 'Alpha/Theta Ratio',
        'X7': 'Beta/Alpha Ratio',
        'X8': 'Spectral Edge Frequency',
        'X9': 'Peak Alpha Frequency',
        'X10': 'Coherence - Frontal',
        'X11': 'Coherence - Temporal',
        'X12': 'Coherence - Parietal',
        'X13': 'Asymmetry Index',
        'X14': 'Hjorth Mobility',
        'X15': 'Hjorth Complexity',
        'X16': 'Sample Entropy'
    }

def preprocess_features(df: pd.DataFrame) -> pd.DataFrame:
    """Preprocess features before prediction"""
    # Add your feature preprocessing logic here
    # Example: scaling, normalization, etc.
    
    # Ensure all required features are present
    required_features = [f'X{i}' for i in range(1, 17)]
    missing_features = [f for f in required_features if f not in df.columns]
    
    if missing_features:
        raise ValueError(f"Missing features: {missing_features}")
    
    # Fill any NaN values
    df = df.fillna(df.median())
    
    # Clip values to reasonable range
    for col in required_features:
        df[col] = df[col].clip(0, 1)
    
    return df[required_features]