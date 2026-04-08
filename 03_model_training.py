# train_model.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, confusion_matrix, roc_auc_score, 
                           roc_curve, accuracy_score, precision_score, recall_score,
                           f1_score, balanced_accuracy_score)
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
import lightgbm as lgb
import shap
import pickle
import joblib
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# ============================================================================
# 1. DATA GENERATION / LOADING
# ============================================================================

def generate_synthetic_eeg_data(n_samples=5000, random_seed=42):
    """
    Generate synthetic EEG data for demonstration
    In production, replace this with loading your actual dataset
    """
    np.random.seed(random_seed)
    
    # Feature columns
    feature_cols = [f'X{i}' for i in range(1, 17)]
    feature_names = {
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
    
    # Generate features with realistic correlations
    data = {}
    
    # Normal distribution base
    for col in feature_cols:
        data[col] = np.random.normal(0.5, 0.15, n_samples)
    
    # Add correlations between related features
    # Alpha and Beta are inversely correlated
    data['X1'] = np.random.normal(0.5, 0.15, n_samples)
    data['X2'] = 0.8 - data['X1'] + np.random.normal(0, 0.1, n_samples)
    
    # Theta and Delta correlate
    data['X3'] = np.random.normal(0.4, 0.1, n_samples)
    data['X4'] = data['X3'] * 0.7 + np.random.normal(0, 0.1, n_samples)
    
    # Ratios
    data['X6'] = data['X1'] / (data['X3'] + 0.01)
    data['X7'] = data['X2'] / (data['X1'] + 0.01)
    
    # Clip to reasonable ranges
    for col in feature_cols:
        data[col] = np.clip(data[col], 0, 1)
    
    df = pd.DataFrame(data)
    
    # Generate labels based on feature patterns
    # Binary risk: 1 = abnormal, 0 = normal
    risk_score = (
        (1 - df['X1']) * 0.2 +  # Low alpha -> risk
        df['X2'] * 0.15 +        # High beta -> risk
        df['X3'] * 0.15 +        # High theta -> risk
        df['X4'] * 0.1 +         # High delta -> risk
        (1 - df['X6']) * 0.1 +   # Low alpha/theta -> risk
        df['X7'] * 0.1 +         # High beta/alpha -> risk
        np.random.normal(0, 0.05, n_samples)
    )
    
    # Normalize risk score to [0, 1]
    risk_score = (risk_score - risk_score.min()) / (risk_score.max() - risk_score.min())
    
    # Binary label
    df['risk_label'] = (risk_score > 0.5).astype(int)
    
    # Multiclass labels based on risk level and specific patterns
    conditions = []
    labels = []
    
    # Normal (Class 0)
    normal_mask = (risk_score < 0.3)
    conditions.append(normal_mask)
    labels.append('Normal')
    
    # Mild Abnormality (Class 1)
    mild_mask = (risk_score >= 0.3) & (risk_score < 0.5) & (df['X1'] > 0.4)
    conditions.append(mild_mask)
    labels.append('Mild Abnormality')
    
    # Moderate Abnormality (Class 2)
    moderate_mask = (risk_score >= 0.5) & (risk_score < 0.7) | ((risk_score >= 0.4) & (df['X2'] > 0.6))
    conditions.append(moderate_mask)
    labels.append('Moderate Abnormality')
    
    # Severe Abnormality (Class 3)
    severe_mask = (risk_score >= 0.7) | ((risk_score >= 0.5) & (df['X3'] > 0.7))
    conditions.append(severe_mask)
    labels.append('Severe Abnormality')
    
    # Assign labels (ensure each sample gets exactly one label)
    df['subtype'] = np.select(conditions, labels, default='Normal')
    
    # Add some noise to labels
    noise_idx = np.random.choice(n_samples, size=int(n_samples * 0.05), replace=False)
    label_map = {'Normal': 0, 'Mild Abnormality': 1, 'Moderate Abnormality': 2, 'Severe Abnormality': 3}
    current_labels = df['subtype'].map(label_map).values
    for idx in noise_idx:
        current_labels[idx] = np.random.choice([0, 1, 2, 3])
    df['subtype'] = pd.Series(current_labels).map({v: k for k, v in label_map.items()})
    
    return df, feature_cols, feature_names

# ============================================================================
# 2. DATA PREPROCESSING
# ============================================================================

def preprocess_data(df, feature_cols, target_col, test_size=0.2, val_size=0.1):
    """Preprocess data: split, scale, encode"""
    
    # Split features and target
    X = df[feature_cols].values
    y = df[target_col].values
    
    # Encode labels for multiclass
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    # First split: train+val vs test
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y_encoded, test_size=test_size, random_state=RANDOM_SEED, stratify=y_encoded
    )
    
    # Second split: train vs validation
    val_size_adj = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_size_adj, random_state=RANDOM_SEED, stratify=y_temp
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    
    return {
        'X_train': X_train_scaled,
        'X_val': X_val_scaled,
        'X_test': X_test_scaled,
        'y_train': y_train,
        'y_val': y_val,
        'y_test': y_test,
        'scaler': scaler,
        'label_encoder': le,
        'feature_cols': feature_cols
    }

# ============================================================================
# 3. MODEL DEFINITION
# ============================================================================

def create_binary_models():
    """Create ensemble of models for binary classification"""
    
    models = {
        'Random Forest': RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=RANDOM_SEED,
            n_jobs=-1
        ),
        'XGBoost': XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            random_state=RANDOM_SEED,
            use_label_encoder=False,
            eval_metric='logloss'
        ),
        'LightGBM': lgb.LGBMClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            random_state=RANDOM_SEED,
            n_jobs=-1
        ),
        'Gradient Boosting': GradientBoostingClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.1,
            random_state=RANDOM_SEED
        ),
        'Neural Network': MLPClassifier(
            hidden_layer_sizes=(128, 64, 32),
            activation='relu',
            solver='adam',
            max_iter=500,
            random_state=RANDOM_SEED
        )
    }
    
    return models

def create_multiclass_models():
    """Create ensemble of models for multiclass classification"""
    
    models = {
        'Random Forest': RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=RANDOM_SEED,
            n_jobs=-1
        ),
        'XGBoost': XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            random_state=RANDOM_SEED,
            use_label_encoder=False,
            eval_metric='mlogloss'
        ),
        'LightGBM': lgb.LGBMClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            random_state=RANDOM_SEED,
            n_jobs=-1
        ),
        'Gradient Boosting': GradientBoostingClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.1,
            random_state=RANDOM_SEED
        )
    }
    
    return models

def create_voting_classifier(models, voting='soft'):
    """Create voting classifier from individual models"""
    
    estimators = [(name, model) for name, model in models.items()]
    voting_clf = VotingClassifier(estimators=estimators, voting=voting, n_jobs=-1)
    
    return voting_clf

# ============================================================================
# 4. MODEL TRAINING AND EVALUATION
# ============================================================================

def train_and_evaluate_models(X_train, y_train, X_val, y_val, X_test, y_test, task_type='binary'):
    """Train and evaluate multiple models"""
    
    results = {}
    best_model = None
    best_score = 0
    
    if task_type == 'binary':
        models = create_binary_models()
    else:
        models = create_multiclass_models()
    
    for name, model in models.items():
        print(f"\n{'='*60}")
        print(f"Training {name} for {task_type} classification...")
        print(f"{'='*60}")
        
        # Train model
        model.fit(X_train, y_train)
        
        # Predictions
        y_val_pred = model.predict(X_val)
        y_test_pred = model.predict(X_test)
        
        if task_type == 'binary':
            y_val_proba = model.predict_proba(X_val)[:, 1]
            y_test_proba = model.predict_proba(X_test)[:, 1]
            
            # Metrics
            val_auc = roc_auc_score(y_val, y_val_proba)
            test_auc = roc_auc_score(y_test, y_test_proba)
            test_acc = accuracy_score(y_test, y_test_pred)
            test_precision = precision_score(y_test, y_test_pred)
            test_recall = recall_score(y_test, y_test_pred)
            test_f1 = f1_score(y_test, y_test_pred)
            
            results[name] = {
                'val_auc': val_auc,
                'test_auc': test_auc,
                'test_accuracy': test_acc,
                'test_precision': test_precision,
                'test_recall': test_recall,
                'test_f1': test_f1,
                'model': model
            }
            
            # Update best model
            if test_auc > best_score:
                best_score = test_auc
                best_model = model
        
        else:
            # Multiclass metrics
            test_acc = accuracy_score(y_test, y_test_pred)
            test_f1_macro = f1_score(y_test, y_test_pred, average='macro')
            test_f1_weighted = f1_score(y_test, y_test_pred, average='weighted')
            
            results[name] = {
                'val_accuracy': accuracy_score(y_val, y_val_pred),
                'test_accuracy': test_acc,
                'test_f1_macro': test_f1_macro,
                'test_f1_weighted': test_f1_weighted,
                'model': model
            }
            
            # Update best model
            if test_acc > best_score:
                best_score = test_acc
                best_model = model
        
        # Print results
        print(f"\n{name} Results:")
        for metric, value in results[name].items():
            if metric != 'model':
                print(f"  {metric}: {value:.4f}")
    
    # Create and evaluate voting classifier
    print(f"\n{'='*60}")
    print(f"Creating Voting Classifier for {task_type} classification...")
    print(f"{'='*60}")
    
    voting_clf = create_voting_classifier(models)
    voting_clf.fit(X_train, y_train)
    
    if task_type == 'binary':
        y_test_proba = voting_clf.predict_proba(X_test)[:, 1]
        y_test_pred = voting_clf.predict(X_test)
        
        test_auc = roc_auc_score(y_test, y_test_proba)
        test_acc = accuracy_score(y_test, y_test_pred)
        test_f1 = f1_score(y_test, y_test_pred)
        
        results['Voting Ensemble'] = {
            'test_auc': test_auc,
            'test_accuracy': test_acc,
            'test_f1': test_f1,
            'model': voting_clf
        }
        
        print(f"\nVoting Ensemble Results:")
        print(f"  test_auc: {test_auc:.4f}")
        print(f"  test_accuracy: {test_acc:.4f}")
        print(f"  test_f1: {test_f1:.4f}")
        
        if test_auc > best_score:
            best_score = test_auc
            best_model = voting_clf
    
    else:
        y_test_pred = voting_clf.predict(X_test)
        test_acc = accuracy_score(y_test, y_test_pred)
        test_f1_macro = f1_score(y_test, y_test_pred, average='macro')
        
        results['Voting Ensemble'] = {
            'test_accuracy': test_acc,
            'test_f1_macro': test_f1_macro,
            'model': voting_clf
        }
        
        print(f"\nVoting Ensemble Results:")
        print(f"  test_accuracy: {test_acc:.4f}")
        print(f"  test_f1_macro: {test_f1_macro:.4f}")
        
        if test_acc > best_score:
            best_score = test_acc
            best_model = voting_clf
    
    return results, best_model

# ============================================================================
# 5. VISUALIZATION FUNCTIONS
# ============================================================================

def plot_confusion_matrix(y_true, y_pred, labels, title='Confusion Matrix'):
    """Plot confusion matrix"""
    
    cm = confusion_matrix(y_true, y_pred)
    
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    ax.set_title(title)
    
    return fig

def plot_roc_curves(models, X_test, y_test, title='ROC Curves'):
    """Plot ROC curves for binary classification"""
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    for name, results in models.items():
        if 'model' in results and hasattr(results['model'], 'predict_proba'):
            y_proba = results['model'].predict_proba(X_test)[:, 1]
            fpr, tpr, _ = roc_curve(y_test, y_proba)
            auc = roc_auc_score(y_test, y_proba)
            ax.plot(fpr, tpr, label=f'{name} (AUC = {auc:.3f})')
    
    ax.plot([0, 1], [0, 1], 'k--', label='Random')
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    return fig

def plot_feature_importance(model, feature_names, title='Feature Importance'):
    """Plot feature importance"""
    
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    elif hasattr(model, 'coef_'):
        importances = np.abs(model.coef_).mean(axis=0)
    else:
        return None
    
    # Sort features by importance
    indices = np.argsort(importances)[::-1]
    
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.bar(range(len(importances)), importances[indices])
    ax.set_xticks(range(len(importances)))
    ax.set_xticklabels([feature_names[i] for i in indices], rotation=45, ha='right')
    ax.set_xlabel('Features')
    ax.set_ylabel('Importance')
    ax.set_title(title)
    
    return fig

def save_shap_explanations(model, X_train, X_test, feature_names, output_path='models/'):
    """Generate and save SHAP explanations"""
    
    # Create SHAP explainer
    if hasattr(model, 'predict_proba'):
        explainer = shap.TreeExplainer(model) if hasattr(model, 'feature_importances_') else shap.KernelExplainer(model.predict_proba, X_train[:100])
        
        # Calculate SHAP values
        shap_values = explainer.shap_values(X_test[:100])
        
        # Save explainer
        joblib.dump(explainer, f'{output_path}/explainer.pkl')
        
        # Plot summary
        fig = plt.figure(figsize=(12, 8))
        shap.summary_plot(shap_values, X_test[:100], feature_names=feature_names, show=False)
        plt.tight_layout()
        plt.savefig(f'{output_path}/shap_summary.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        return explainer, shap_values
    
    return None, None

# ============================================================================
# 6. MAIN TRAINING PIPELINE
# ============================================================================

def main():
    """Main training pipeline"""
    
    print("="*80)
    print("EEG Triage Lens Pro - Model Training Pipeline")
    print("="*80)
    
    # Create output directory
    import os
    os.makedirs('models', exist_ok=True)
    os.makedirs('results', exist_ok=True)
    
    # 1. Load/Generate Data
    print("\n1. Loading/Generating EEG data...")
    df, feature_cols, feature_names = generate_synthetic_eeg_data(n_samples=5000)
    print(f"   Generated {len(df)} samples")
    print(f"   Features: {len(feature_cols)}")
    print(f"   Binary risk distribution: {df['risk_label'].value_counts().to_dict()}")
    print(f"   Subtype distribution: {df['subtype'].value_counts().to_dict()}")
    
    # Save raw data
    df.to_csv('results/eeg_raw_data.csv', index=False)
    
    # 2. Binary Classification (Risk Detection)
    print("\n" + "="*80)
    print("2. Training Binary Classification Models (Risk Detection)")
    print("="*80)
    
    binary_data = preprocess_data(df, feature_cols, 'risk_label')
    binary_results, binary_model = train_and_evaluate_models(
        binary_data['X_train'], binary_data['y_train'],
        binary_data['X_val'], binary_data['y_val'],
        binary_data['X_test'], binary_data['y_test'],
        task_type='binary'
    )
    
    # Save binary model
    joblib.dump(binary_model, 'models/binary_model.pkl')
    joblib.dump(binary_data['scaler'], 'models/binary_scaler.pkl')
    
    # Plot binary results
    fig_cm = plot_confusion_matrix(
        binary_data['y_test'], binary_model.predict(binary_data['X_test']),
        ['Normal', 'Abnormal'], 'Binary Classification - Confusion Matrix'
    )
    fig_cm.savefig('results/binary_confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.close(fig_cm)
    
    # 3. Multiclass Classification (Subtype Prediction)
    print("\n" + "="*80)
    print("3. Training Multiclass Classification Models (Subtype Prediction)")
    print("="*80)
    
    multiclass_data = preprocess_data(df, feature_cols, 'subtype')
    multiclass_results, multiclass_model = train_and_evaluate_models(
        multiclass_data['X_train'], multiclass_data['y_train'],
        multiclass_data['X_val'], multiclass_data['y_val'],
        multiclass_data['X_test'], multiclass_data['y_test'],
        task_type='multiclass'
    )
    
    # Save multiclass model
    joblib.dump(multiclass_model, 'models/multiclass_model.pkl')
    joblib.dump(multiclass_data['scaler'], 'models/multiclass_scaler.pkl')
    joblib.dump(multiclass_data['label_encoder'], 'models/label_encoder.pkl')
    
    # Plot multiclass results
    y_test_pred = multiclass_model.predict(multiclass_data['X_test'])
    fig_cm_multi = plot_confusion_matrix(
        multiclass_data['y_test'], y_test_pred,
        multiclass_data['label_encoder'].classes_,
        'Multiclass Classification - Confusion Matrix'
    )
    fig_cm_multi.savefig('results/multiclass_confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.close(fig_cm_multi)
    
    # 4. Feature Importance Analysis
    print("\n4. Analyzing Feature Importance...")
    
    # Binary model feature importance
    if hasattr(binary_model, 'feature_importances_'):
        fig_imp_bin = plot_feature_importance(
            binary_model, [feature_names.get(col, col) for col in feature_cols],
            'Binary Model - Feature Importance'
        )
        if fig_imp_bin:
            fig_imp_bin.savefig('results/binary_feature_importance.png', dpi=300, bbox_inches='tight')
            plt.close(fig_imp_bin)
    
    # Multiclass model feature importance
    if hasattr(multiclass_model, 'feature_importances_'):
        fig_imp_multi = plot_feature_importance(
            multiclass_model, [feature_names.get(col, col) for col in feature_cols],
            'Multiclass Model - Feature Importance'
        )
        if fig_imp_multi:
            fig_imp_multi.savefig('results/multiclass_feature_importance.png', dpi=300, bbox_inches='tight')
            plt.close(fig_imp_multi)
    
    # 5. SHAP Explanations
    print("\n5. Generating SHAP Explanations...")
    
    # SHAP for binary model
    shap_explainer_bin, shap_values_bin = save_shap_explanations(
        binary_model, binary_data['X_train'], binary_data['X_test'],
        [feature_names.get(col, col) for col in feature_cols],
        output_path='models/'
    )
    
    # 6. Save Results Summary
    print("\n6. Saving Results Summary...")
    
    # Save binary results
    binary_summary = []
    for name, results in binary_results.items():
        binary_summary.append({
            'Model': name,
            'Test AUC': results.get('test_auc', 0),
            'Test Accuracy': results.get('test_accuracy', 0),
            'Test F1': results.get('test_f1', 0)
        })
    
    binary_df = pd.DataFrame(binary_summary)
    binary_df.to_csv('results/binary_model_comparison.csv', index=False)
    
    # Save multiclass results
    multiclass_summary = []
    for name, results in multiclass_results.items():
        multiclass_summary.append({
            'Model': name,
            'Test Accuracy': results.get('test_accuracy', 0),
            'Test F1 (Macro)': results.get('test_f1_macro', 0),
            'Test F1 (Weighted)': results.get('test_f1_weighted', 0)
        })
    
    multiclass_df = pd.DataFrame(multiclass_summary)
    multiclass_df.to_csv('results/multiclass_model_comparison.csv', index=False)
    
    # 7. Print Final Summary
    print("\n" + "="*80)
    print("TRAINING COMPLETE - SUMMARY")
    print("="*80)
    
    print("\nBinary Classification Results:")
    print(binary_df.to_string(index=False))
    
    print("\nMulticlass Classification Results:")
    print(multiclass_df.to_string(index=False))
    
    # Best models
    best_binary = binary_df.loc[binary_df['Test AUC'].idxmax()]
    best_multiclass = multiclass_df.loc[multiclass_df['Test Accuracy'].idxmax()]
    
    print(f"\nBest Binary Model: {best_binary['Model']} (AUC: {best_binary['Test AUC']:.4f})")
    print(f"Best Multiclass Model: {best_multiclass['Model']} (Accuracy: {best_multiclass['Test Accuracy']:.4f})")
    
    print("\n✅ Models saved to 'models/' directory")
    print("✅ Results saved to 'results/' directory")
    print("\nYou can now run the Streamlit app with:")
    print("streamlit run app.py")
    
    return binary_model, multiclass_model, binary_data, multiclass_data

# ============================================================================
# 8. MODEL EVALUATION ON HOLDOUT SET
# ============================================================================

def evaluate_on_holdout(binary_model, multiclass_model, binary_data, multiclass_data):
    """Evaluate models on holdout test set"""
    
    print("\n" + "="*80)
    print("FINAL MODEL EVALUATION ON HOLDOUT TEST SET")
    print("="*80)
    
    # Binary evaluation
    print("\nBinary Classification:")
    y_test_bin = binary_data['y_test']
    y_pred_bin = binary_model.predict(binary_data['X_test'])
    y_proba_bin = binary_model.predict_proba(binary_data['X_test'])[:, 1]
    
    print(f"  Accuracy: {accuracy_score(y_test_bin, y_pred_bin):.4f}")
    print(f"  Precision: {precision_score(y_test_bin, y_pred_bin):.4f}")
    print(f"  Recall: {recall_score(y_test_bin, y_pred_bin):.4f}")
    print(f"  F1-Score: {f1_score(y_test_bin, y_pred_bin):.4f}")
    print(f"  AUC-ROC: {roc_auc_score(y_test_bin, y_proba_bin):.4f}")
    
    # Multiclass evaluation
    print("\nMulticlass Classification:")
    y_test_multi = multiclass_data['y_test']
    y_pred_multi = multiclass_model.predict(multiclass_data['X_test'])
    
    print(f"  Accuracy: {accuracy_score(y_test_multi, y_pred_multi):.4f}")
    print(f"  Balanced Accuracy: {balanced_accuracy_score(y_test_multi, y_pred_multi):.4f}")
    print("\n  Classification Report:")
    print(classification_report(
        y_test_multi, y_pred_multi,
        target_names=multiclass_data['label_encoder'].classes_
    ))

# ============================================================================
# 9. EXPORT FOR PRODUCTION
# ============================================================================

def export_for_production(binary_model, multiclass_model, binary_scaler, 
                          multiclass_scaler, label_encoder, feature_cols):
    """Export models in production-ready format"""
    
    # Save all models and preprocessors
    model_package = {
        'binary_model': binary_model,
        'multiclass_model': multiclass_model,
        'binary_scaler': binary_scaler,
        'multiclass_scaler': multiclass_scaler,
        'label_encoder': label_encoder,
        'feature_columns': feature_cols,
        'model_version': '1.0.0',
        'training_date': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')
    }
    
    joblib.dump(model_package, 'models/model_package.pkl')
    
    # Also save as separate files for easier loading
    joblib.dump(binary_model, 'models/binary_model_prod.pkl')
    joblib.dump(multiclass_model, 'models/multiclass_model_prod.pkl')
    joblib.dump(binary_scaler, 'models/binary_scaler_prod.pkl')
    joblib.dump(multiclass_scaler, 'models/multiclass_scaler_prod.pkl')
    joblib.dump(label_encoder, 'models/label_encoder_prod.pkl')
    
    print("\n✅ Models exported to 'models/' directory")
    print("   - model_package.pkl (complete package)")
    print("   - binary_model_prod.pkl")
    print("   - multiclass_model_prod.pkl")
    print("   - binary_scaler_prod.pkl")
    print("   - multiclass_scaler_prod.pkl")
    print("   - label_encoder_prod.pkl")

# ============================================================================
# RUN TRAINING
# ============================================================================

if __name__ == "__main__":
    # Run full training pipeline
    binary_model, multiclass_model, binary_data, multiclass_data = main()
    
    # Evaluate on holdout
    evaluate_on_holdout(binary_model, multiclass_model, binary_data, multiclass_data)
    
    # Export for production
    export_for_production(
        binary_model,
        multiclass_model,
        binary_data['scaler'],
        multiclass_data['scaler'],
        multiclass_data['label_encoder'],
        binary_data['feature_cols']
    )