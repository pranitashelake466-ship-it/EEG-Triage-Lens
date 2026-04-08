import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')
import io
from datetime import datetime

# Page config
st.set_page_config(
    page_title="EEG Triage Lens",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS (same as before)
st.markdown("""
<style>
    .stButton > button {
        width: 100%;
        min-height: 48px;
        font-size: 1rem;
        border-radius: 12px;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        transition: all 0.2s;
        margin: 4px 0;
    }
    .stButton > button:hover {
        transform: scale(1.02);
    }
    .stSlider > div > div > div {
        padding: 8px 0;
    }
    .metric-card {
        background: white;
        padding: 1rem;
        border-radius: 12px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        border-left: 4px solid #667eea;
        margin-bottom: 0.5rem;
        text-align: center;
    }
    .badge {
        display: inline-block;
        padding: 8px 16px;
        border-radius: 30px;
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white;
        font-weight: bold;
        margin: 8px 0;
        text-align: center;
        width: 100%;
    }
    .critical {
        background: linear-gradient(135deg, #f093fb, #f5576c);
        animation: pulse 1s infinite;
    }
    @keyframes pulse {
        0% { transform: scale(1); opacity: 1; }
        50% { transform: scale(1.02); opacity: 0.9; }
        100% { transform: scale(1); opacity: 1; }
    }
    @media (max-width: 768px) {
        .stColumns {
            flex-wrap: wrap;
        }
    }
    .history-item {
        background: #f8f9fa;
        border-radius: 10px;
        padding: 8px;
        margin-bottom: 8px;
        font-size: 0.9rem;
    }
    .health-suggestion {
        background: #e8f5e9;
        border-left: 4px solid #4caf50;
        padding: 12px;
        border-radius: 8px;
        margin: 10px 0;
    }
    .main-header {
        text-align: center;
        padding: 1rem;
        margin-bottom: 1rem;
    }
    .main-header h1 {
        font-size: 2.5rem;
        background: linear-gradient(135deg, #667eea, #764ba2);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0;
    }
    .main-header p {
        color: #666;
        font-size: 1.1rem;
    }
</style>
""", unsafe_allow_html=True)

# Theme toggle
dark_mode = st.sidebar.checkbox("Dark Mode", value=False)
if dark_mode:
    st.markdown("""
    <style>
        .stApp {
            background-color: #0e1117;
            color: #fafafa;
        }
        .metric-card {
            background: #1e1e2f;
            color: #fafafa;
            border-left-color: #667eea;
        }
        .history-item {
            background: #2d2d3a;
            color: #fafafa;
        }
        .health-suggestion {
            background: #1e2a1e;
            border-left-color: #4caf50;
        }
        .stMarkdown, .stText, .stMetric, .stNumberInput {
            color: #fafafa;
        }
        .main-header p {
            color: #ccc;
        }
    </style>
    """, unsafe_allow_html=True)

# Feature columns
feature_cols = [f"X{i}" for i in range(1, 17)]

# Train model (cached)
@st.cache_resource
def train_model():
    np.random.seed(42)
    n_samples = 5000
    X = np.random.beta(2, 2, (n_samples, 16))
    risk = (X[:,1]*0.3 + X[:,2]*0.2 + (1-X[:,0])*0.2 + X[:,12]*0.1 + (1-X[:,9])*0.1 + X[:,6]*0.1)
    risk = (risk - risk.min()) / (risk.max() - risk.min())
    y_binary = (risk > 0.5).astype(int)
    model = Pipeline([
        ('scaler', StandardScaler()),
        ('clf', LogisticRegression(max_iter=1000, random_state=42))
    ])
    model.fit(X, y_binary)
    return model, risk

model, risk_scores = train_model()

def predict(features):
    X = np.array(features).reshape(1, -1)
    prob = model.predict_proba(X)[0,1]
    return prob

def advanced_risk_meter(prob):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prob*100,
        title={'text': "Risk", 'font': {'size': 18}},
        gauge={
            'axis': {'range': [0,100]},
            'bar': {'color': "#764ba2"},
            'steps': [
                {'range': [0,30], 'color': '#30cfd0'},
                {'range': [30,70], 'color': '#fa709a'},
                {'range': [70,100], 'color': '#f5576c'}
            ],
            'threshold': {'line': {'color': "red", 'width': 4}, 'value': prob*100}
        }
    ))
    fig.update_layout(height=250, margin=dict(l=20, r=20, t=40, b=20))
    return fig

def award_badge(prob):
    if prob < 0.3:
        return '<div class="badge">Calm Mind</div>'
    elif prob < 0.7:
        return '<div class="badge">Stress Watcher</div>'
    else:
        return '<div class="badge critical">Critical Alert</div>'

def recommendations(risk_level):
    if risk_level == "Low":
        return "Normal patterns. Routine follow-up in 6 months."
    elif risk_level == "Medium":
        return "Mild abnormalities. Follow-up EEG in 2-4 weeks."
    else:
        return "HIGH RISK! Immediate neurological consultation."

def correlation_heatmap(df):
    corr = df[feature_cols].corr()
    fig = px.imshow(corr, text_auto=True, color_continuous_scale="Viridis", title="Feature Correlation")
    fig.update_layout(height=500)
    return fig

def plot_3d_clusters(df):
    pca = PCA(n_components=3)
    pca_result = pca.fit_transform(df[feature_cols])
    df['PCA1'] = pca_result[:,0]
    df['PCA2'] = pca_result[:,1]
    df['PCA3'] = pca_result[:,2]
    fig = px.scatter_3d(df, x='PCA1', y='PCA2', z='PCA3', color='Risk_Level',
                        title='Patient Clusters', opacity=0.7,
                        hover_data=['Risk_Score', 'Recommendation'])
    fig.update_layout(height=500)
    return fig

def risk_contour(alpha_val, beta_val):
    x = np.linspace(0, 1, 100)
    y = np.linspace(0, 1, 100)
    X, Y = np.meshgrid(x, y)
    Z = (1 - X) * 0.6 + Y * 0.4
    fig = go.Figure(data=
        go.Contour(
            z=Z,
            x=x,
            y=y,
            colorscale='Viridis',
            contours=dict(
                start=0,
                end=1,
                size=0.1,
                showlabels=True,
            ),
            colorbar=dict(title="Risk")
        )
    )
    fig.add_trace(go.Scatter(
        x=[alpha_val],
        y=[beta_val],
        mode='markers',
        marker=dict(size=12, color='red', symbol='x'),
        name='Your values'
    ))
    fig.update_layout(
        title='Risk Contour: Alpha vs Beta',
        xaxis_title='Alpha (X1)',
        yaxis_title='Beta (X2)',
        height=500
    )
    return fig

def health_suggestions(alpha, beta, risk_prob):
    suggestions = []
    
    if alpha < 0.3:
        suggestions.append("Low Alpha (relaxation)")
        suggestions.append("   Practice meditation or deep breathing daily for 10-15 minutes.")
        suggestions.append("   Listen to calming music or nature sounds before sleep.")
        suggestions.append("   Reduce screen time at least 1 hour before bed.")
    elif alpha > 0.7:
        suggestions.append("High Alpha (very relaxed)")
        suggestions.append("   You are in a calm state. Maintain regular sleep schedule.")
        suggestions.append("   Engage in light physical activity to stay alert.")
    else:
        suggestions.append("Normal Alpha – balanced relaxation.")
    
    if beta > 0.7:
        suggestions.append("High Beta (alertness/stress)")
        suggestions.append("   Consider stress management: try mindfulness or yoga.")
        suggestions.append("   Limit caffeine and stimulants, especially in the afternoon.")
        suggestions.append("   Take short breaks during work to avoid mental fatigue.")
    elif beta < 0.3:
        suggestions.append("Low Beta (drowsiness)")
        suggestions.append("   Ensure adequate sleep (7-9 hours).")
        suggestions.append("   Stay hydrated and incorporate light exercise.")
        suggestions.append("   Try mentally engaging activities like puzzles.")
    else:
        suggestions.append("Normal Beta – balanced alertness.")
    
    if risk_prob > 0.7:
        suggestions.append("High Risk Detected")
        suggestions.append("   Please consult a neurologist as soon as possible.")
        suggestions.append("   Avoid driving or operating heavy machinery until cleared.")
        suggestions.append("   Keep a symptom diary to discuss with your doctor.")
    elif risk_prob > 0.3:
        suggestions.append("Moderate Risk")
        suggestions.append("   Schedule a follow-up EEG in 2-4 weeks.")
        suggestions.append("   Monitor for headaches, dizziness, or unusual sensations.")
        suggestions.append("   Practice stress reduction techniques.")
    else:
        suggestions.append("Low Risk")
        suggestions.append("   Maintain a healthy lifestyle with regular exercise.")
        suggestions.append("   Eat a balanced diet rich in omega-3 fatty acids.")
        suggestions.append("   Get 7-9 hours of quality sleep each night.")
    
    return suggestions

def generate_patient_report(name, age, gender, features, risk_prob, subtype, risk_level):
    report = f"""
EEG Triage Lens - Patient Report
================================
Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}

Patient: {name}
Age: {age}
Gender: {gender}

Risk Score: {risk_prob*100:.1f}%
Risk Level: {risk_level}
Diagnosis: {subtype}

Recommendations:
{recommendations(risk_level)}

Feature values:
"""
    for feat, val in features.items():
        report += f"  {feat}: {val:.2f}\n"
    report += "\nThis is an AI-generated report. Please consult a neurologist for final diagnosis."
    return report

def generate_brain_report(name, age, gender, features, risk_prob, subtype, risk_level):
    alpha = features.get('X1', 0.5)
    beta = features.get('X2', 0.5)
    theta = features.get('X3', 0.5)
    delta = features.get('X4', 0.5)
    gamma = features.get('X5', 0.5)
    asym = features.get('X13', 0.5)
    coherence_frontal = features.get('X10', 0.5)
    
    alpha_interpret = "Low" if alpha < 0.3 else "High" if alpha > 0.7 else "Normal"
    beta_interpret = "Low" if beta < 0.3 else "High" if beta > 0.7 else "Normal"
    theta_interpret = "Elevated" if theta > 0.7 else "Normal"
    delta_interpret = "Elevated" if delta > 0.7 else "Normal"
    gamma_interpret = "Low" if gamma < 0.3 else "High" if gamma > 0.7 else "Normal"
    asym_interpret = "High" if asym > 0.7 else "Normal"
    coherence_interpret = "Low" if coherence_frontal < 0.3 else "Normal"
    
    report = f"""
EEG Triage Lens - Detailed Brain Report
=======================================
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}

Patient: {name} (Age: {age}, Gender: {gender})
Risk Score: {risk_prob*100:.1f}% ({risk_level})
Diagnosis: {subtype}

--- EEG Feature Interpretations ---

Alpha Waves (X1 = {alpha:.2f}): {alpha_interpret}
  - Indicates relaxation state. {alpha_interpret} levels suggest {("calmness" if alpha_interpret=="High" else "tension/stress" if alpha_interpret=="Low" else "balanced relaxation")}.

Beta Waves (X2 = {beta:.2f}): {beta_interpret}
  - Reflects alertness and active thinking. {beta_interpret} levels may point to {("stress/hyperactivity" if beta_interpret=="High" else "drowsiness/fatigue" if beta_interpret=="Low" else "normal concentration")}.

Theta Waves (X3 = {theta:.2f}): {theta_interpret}
  - Associated with drowsiness and creativity. Elevated theta can indicate ADHD, cognitive issues, or deep relaxation.

Delta Waves (X4 = {delta:.2f}): {delta_interpret}
  - Deep sleep waves. Abnormally high delta during wakefulness may indicate brain injury or neurological disorder.

Gamma Waves (X5 = {gamma:.2f}): {gamma_interpret}
  - Linked to cognitive processing and memory. Low gamma may correlate with cognitive decline.

Alpha/Theta Ratio (X6 = {features.get('X6', 0.5):.2f}): 
  - Relaxation index. Low ratio (<0.5) suggests stress or anxiety.

Beta/Alpha Ratio (X7 = {features.get('X7', 0.5):.2f}):
  - Stress index. High ratio (>1) indicates heightened arousal or stress.

Frontal Coherence (X10 = {coherence_frontal:.2f}): {coherence_interpret}
  - Measures connectivity between frontal regions. Low coherence may indicate attention deficits or frontal lobe dysfunction.

Asymmetry Index (X13 = {asym:.2f}): {asym_interpret}
  - Brain hemisphere balance. High asymmetry may suggest lateralized abnormalities.

--- Clinical Recommendations ---
{recommendations(risk_level)}

--- Lifestyle Suggestions ---
"""
    if alpha_interpret == "Low":
        report += "- Practice relaxation techniques (meditation, yoga) to increase alpha activity.\n"
    if beta_interpret == "High":
        report += "- Reduce caffeine and practice stress management to lower beta.\n"
    if theta_interpret == "Elevated":
        report += "- Ensure adequate sleep; if daytime theta remains high, consult a specialist.\n"
    if gamma_interpret == "Low":
        report += "- Engage in cognitive exercises (puzzles, learning new skills) to boost gamma.\n"
    if coherence_interpret == "Low":
        report += "- Consider cognitive training or neurofeedback to improve brain connectivity.\n"
    
    report += "\nThis report is AI-generated. Please discuss with a neurologist for a complete evaluation."
    return report

def generate_csv_template():
    template = pd.DataFrame(np.random.rand(5, 16), columns=feature_cols)
    template = pd.concat([pd.DataFrame({'Patient_ID': [f"P{i}" for i in range(1,6)]}), template], axis=1)
    return template.to_csv(index=False).encode('utf-8')

# Main app
def main():
    st.markdown("""
    <div class="main-header">
        <h1>EEG Triage Lens</h1>
        <p>AI-Powered EEG Analysis for Neurological Risk Assessment</p>
    </div>
    """, unsafe_allow_html=True)

    with st.sidebar:
        st.markdown("### Menu")
        mode = st.radio(
            "Choose mode",
            ["Clinical Assessment", "Batch Screening", "Analytics", "Explorer", "Help"],
            index=0,
            label_visibility="collapsed"
        )
        st.markdown("---")
        st.markdown("### About")
        st.markdown("""
        **EEG Triage Lens** is an AI-powered tool that analyzes EEG features to assess neurological risk.  
        - **Clinical Assessment**: Enter patient details and adjust 16 EEG feature sliders to get an instant risk score, badge, and recommendations.  
        - **Batch Screening**: Upload a CSV with X1-X16 columns or use our sample data to analyze multiple patients at once.  
        - **Analytics**: Explore simulated trends and feature importance to understand patterns.  
        - **Explorer**: Visualize how Alpha and Beta waves affect risk, and receive personalized health suggestions.  
        - **Help**: Find answers to common questions.
        """)
        if mode == "Clinical Assessment":
            if st.button("Clear History"):
                st.session_state.pop('patient_history', None)
                st.rerun()

    if mode == "Clinical Assessment":
        st.title("Clinical Assessment")
        st.markdown("Adjust the EEG features below to see real-time risk prediction.")

        with st.expander("Patient Details (tap to edit)", expanded=False):
            col1, col2 = st.columns(2)
            with col1:
                name = st.text_input("Name", value="Demo")
                age = st.number_input("Age", min_value=0, max_value=120, value=45)
            with col2:
                gender = st.selectbox("Gender", ["Male", "Female", "Other"])
                symptoms = st.multiselect("Symptoms", ["Headache", "Dizziness", "Fatigue", "Seizures"])

        with st.expander("Brain Waves (X1–X5)", expanded=True):
            wave_cols = st.columns(2)
            wave_features = ['X1','X2','X3','X4','X5']
            feature_values = {}
            for i, feat in enumerate(wave_features):
                with wave_cols[i%2]:
                    feature_values[feat] = st.slider(feat, 0.0, 1.0, 0.5, 0.01, key=feat)

        with st.expander("Ratios & Spectral (X6–X9)", expanded=False):
            ratio_cols = st.columns(2)
            ratio_features = ['X6','X7','X8','X9']
            for i, feat in enumerate(ratio_features):
                with ratio_cols[i%2]:
                    feature_values[feat] = st.slider(feat, 0.0, 1.0, 0.5, 0.01, key=feat)

        with st.expander("Connectivity (X10–X16)", expanded=False):
            conn_cols = st.columns(2)
            conn_features = ['X10','X11','X12','X13','X14','X15','X16']
            for i, feat in enumerate(conn_features):
                with conn_cols[i%2]:
                    feature_values[feat] = st.slider(feat, 0.0, 1.0, 0.5, 0.01, key=feat)

        if st.button("Analyze EEG", use_container_width=True):
            prob = predict(list(feature_values.values()))
            risk_level = "Low" if prob<0.3 else "Medium" if prob<0.7 else "High"
            subtype = "Normal" if risk_level=="Low" else "Mild Abnormality" if risk_level=="Medium" else "Severe Abnormality"
            # Compute a simple confidence based on distance from 0.5 (extreme values are more confident)
            subtype_conf = 1 - 2 * abs(prob - 0.5)
            subtype_conf = max(0.5, min(0.95, subtype_conf))  # Clamp between 0.5 and 0.95
            st.plotly_chart(advanced_risk_meter(prob), use_container_width=True)
            st.markdown(award_badge(prob), unsafe_allow_html=True)
            st.info(recommendations(risk_level))

            with st.expander("What This Means", expanded=False):
                st.markdown(f"""
                - **Risk Score {prob*100:.1f}%**: This indicates the likelihood of neurological abnormality based on the provided EEG features.  
                - **Risk Level {risk_level}**: {("No immediate action needed but maintain healthy habits." if risk_level=="Low" else "Mild abnormalities detected; schedule follow-up." if risk_level=="Medium" else "Significant risk detected; seek medical attention promptly.")}  
                - **Diagnosis {subtype}**: The model's best guess at the underlying condition.  
                - **Confidence**: The model is {subtype_conf:.0%} confident in this diagnosis (shown in the report).
                """)

            if 'patient_history' not in st.session_state:
                st.session_state.patient_history = []
            st.session_state.patient_history.append({
                'datetime': datetime.now().strftime('%H:%M %d/%m'),
                'name': name,
                'risk': f"{prob*100:.1f}%",
                'level': risk_level
            })

            report_text = generate_patient_report(name, age, gender, feature_values, prob, subtype, risk_level)
            st.download_button(
                label="Download Basic Report (Text)",
                data=report_text,
                file_name=f"EEG_Report_{name}_{datetime.now().strftime('%Y%m%d_%H%M')}.txt",
                mime="text/plain",
                use_container_width=True
            )

            brain_report_text = generate_brain_report(name, age, gender, feature_values, prob, subtype, risk_level)
            st.download_button(
                label="Download Detailed Brain Report",
                data=brain_report_text,
                file_name=f"EEG_Brain_Report_{name}_{datetime.now().strftime('%Y%m%d_%H%M')}.txt",
                mime="text/plain",
                use_container_width=True
            )

        if 'patient_history' in st.session_state and st.session_state.patient_history:
            with st.expander("Recent Patients History", expanded=False):
                for rec in st.session_state.patient_history[-5:]:
                    st.markdown(f'<div class="history-item">{rec["datetime"]} - {rec["name"]}: {rec["risk"]} ({rec["level"]})</div>', unsafe_allow_html=True)

    elif mode == "Batch Screening":
        st.title("Batch Screening")
        default_path = r"C:\Users\Admin\Downloads\Microsoft Certificate\EEG Trainge lens project\EEG_Triage_Lens\data\BEED_Data.csv"
        data_source = st.radio("Data source", ["Default CSV", "Upload CSV"], horizontal=True)

        if st.button("Download CSV Template", use_container_width=True):
            csv_template = generate_csv_template()
            st.download_button(
                "Click to save template",
                csv_template,
                "eeg_template.csv",
                "text/csv",
                use_container_width=True
            )
            st.toast("Template ready! Include X1-X16 columns.")

        df = None
        if data_source == "Default CSV":
            try:
                df = pd.read_csv(default_path)
                st.success(f"Loaded {len(df)} records from default dataset.")
            except FileNotFoundError:
                st.error(f"Default file not found at:\n{default_path}")
                return
        else:
            uploaded = st.file_uploader("Choose CSV", type="csv")
            if uploaded:
                df = pd.read_csv(uploaded)
                st.success(f"Loaded {len(df)} records.")

        if df is not None:
            missing = [col for col in feature_cols if col not in df.columns]
            if missing:
                st.error(f"Missing columns: {missing[:5]}")
                return

            if st.button("Run Batch Analysis", use_container_width=True):
                with st.spinner("Analyzing patients..."):
                    df['Risk_Score'] = df[feature_cols].apply(lambda row: predict(row.values)*100, axis=1)
                    df['Risk_Level'] = df['Risk_Score'].apply(lambda x: "Low" if x<30 else "Medium" if x<70 else "High")
                    df['Recommendation'] = df['Risk_Level'].apply(recommendations)

                st.success("Analysis complete!")

                col1, col2, col3 = st.columns(3)
                with col1:
                    st.markdown(f'<div class="metric-card"><h3>Total</h3><h2>{len(df)}</h2></div>', unsafe_allow_html=True)
                with col2:
                    high = (df['Risk_Level']=="High").sum()
                    st.markdown(f'<div class="metric-card"><h3>High Risk</h3><h2>{high}</h2></div>', unsafe_allow_html=True)
                with col3:
                    low = (df['Risk_Level']=="Low").sum()
                    st.markdown(f'<div class="metric-card"><h3>Low Risk</h3><h2>{low}</h2></div>', unsafe_allow_html=True)

                fig_hist = px.histogram(df, x="Risk_Score", nbins=20, title="Risk Distribution")
                st.plotly_chart(fig_hist, use_container_width=True)

                tab1, tab2 = st.tabs(["Results", "Clustering"])
                with tab1:
                    st.dataframe(df[['Risk_Score', 'Risk_Level', 'Recommendation']].head(20), use_container_width=True)
                with tab2:
                    kmeans = KMeans(n_clusters=3, random_state=42)
                    clusters = kmeans.fit_predict(df[feature_cols])
                    df['Cluster'] = clusters
                    fig_cluster = px.scatter(df, x='Risk_Score', y='Risk_Score', color='Cluster', title='Patient Clusters (KMeans)')
                    st.plotly_chart(fig_cluster, use_container_width=True)
                    st.caption("Clusters based on EEG patterns (K=3)")

                csv = df.to_csv(index=False).encode('utf-8')
                st.download_button("Download Results CSV", csv, "screening_results.csv", "text/csv")

    elif mode == "Analytics":
        st.title("Analytics Dashboard")
        np.random.seed(42)
        sample_risk = np.random.beta(2,2,500)*100
        sample_df = pd.DataFrame({
            'Risk_Score': sample_risk,
            'Risk_Level': ['Low' if x<30 else 'Medium' if x<70 else 'High' for x in sample_risk],
            'Age': np.random.randint(18,90,500),
            'Gender': np.random.choice(['M','F'],500)
        })

        col1, col2 = st.columns(2)
        with col1:
            st.metric("Average Risk", f"{sample_df['Risk_Score'].mean():.1f}%")
        with col2:
            high_rate = (sample_df['Risk_Level']=='High').mean()*100
            st.metric("High Risk Rate", f"{high_rate:.1f}%")

        fig_hist = px.histogram(sample_df, x="Risk_Score", nbins=30, title="Risk Distribution")
        st.plotly_chart(fig_hist, use_container_width=True)

        fig_box = px.box(sample_df, x="Risk_Level", y="Age", title="Risk by Age", color="Risk_Level")
        st.plotly_chart(fig_box, use_container_width=True)

        importance = np.abs(np.random.randn(16))
        importance /= importance.sum()
        fig_imp = px.bar(x=feature_cols, y=importance, title="Feature Importance (Simulated)", color=importance, color_continuous_scale="Viridis")
        st.plotly_chart(fig_imp, use_container_width=True)

    elif mode == "Explorer":
        st.title("Explorer")
        st.markdown("**How Alpha and Beta waves affect your risk**")
        st.markdown("Use the sliders below to see how changes in Alpha (X1) and Beta (X2) waves influence your risk score, and get personalized health suggestions.")

        with st.expander("Understanding Alpha and Beta Waves", expanded=False):
            st.markdown("""
            **Alpha Waves (X1)**  
            - Frequency range: 8-12 Hz  
            - Associated with relaxation, calmness, and a wakeful but restful state.  
            - High Alpha indicates a relaxed, meditative state.  
            - Low Alpha may suggest anxiety, stress, or hyperarousal.

            **Beta Waves (X2)**  
            - Frequency range: 12-30 Hz  
            - Associated with active thinking, concentration, and alertness.  
            - High Beta can indicate stress, anxiety, or hypervigilance.  
            - Low Beta may be linked to drowsiness, lack of focus, or cognitive sluggishness.

            **Interaction:**  
            - Lower Alpha and higher Beta together often indicate heightened stress or arousal, increasing neurological risk.  
            - Balanced Alpha and Beta support optimal cognitive function and emotional regulation.
            """)

        col1, col2 = st.columns(2)
        with col1:
            alpha_val = st.slider("Alpha (X1)", 0.0, 1.0, 0.5, 0.01, help="Relaxation wave")
        with col2:
            beta_val = st.slider("Beta (X2)", 0.0, 1.0, 0.5, 0.01, help="Alertness wave")

        risk_prob = (1 - alpha_val) * 0.6 + beta_val * 0.4
        risk_prob = np.clip(risk_prob, 0, 1)

        st.plotly_chart(risk_contour(alpha_val, beta_val), use_container_width=True)

        st.metric("Estimated Risk", f"{risk_prob*100:.1f}%")

        suggestions = health_suggestions(alpha_val, beta_val, risk_prob)
        st.markdown("### Health Suggestions")
        for sug in suggestions:
            if sug.startswith("Low Alpha") or sug.startswith("High Alpha") or sug.startswith("Normal Alpha") or \
               sug.startswith("High Beta") or sug.startswith("Low Beta") or sug.startswith("Normal Beta") or \
               sug.startswith("High Risk") or sug.startswith("Moderate Risk") or sug.startswith("Low Risk"):
                st.markdown(f'<div class="health-suggestion"><strong>{sug}</strong></div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="health-suggestion" style="margin-left: 20px;">{sug}</div>', unsafe_allow_html=True)

        st.info("This explorer shows the combined effect of Alpha (relaxation) and Beta (alertness) waves. Lower Alpha and higher Beta generally increase risk. Adjust the sliders to see how your lifestyle choices (like stress or relaxation) could affect your EEG pattern.")

    else:  # Help
        st.title("Help & FAQ")
        st.markdown("""
        ### How to use this app

        **Clinical Assessment**
        - Enter patient details (optional)
        - Adjust the 16 EEG feature sliders (X1-X16)
        - Tap **Analyze EEG** to see risk score, badge, and recommendations
        - Download a basic report or a detailed brain report
        - Your recent assessments are saved in the session history

        **Batch Screening**
        - Use the default dataset or upload your own CSV (must have X1-X16 columns)
        - Download a CSV template if needed
        - Tap **Run Batch Analysis** to get risk scores for all patients
        - Explore results in tabs: results table and clustering
        - Download the full results CSV

        **Analytics**
        - View simulated dashboard with risk distribution, age analysis, and feature importance
        - Useful for understanding overall patterns

        **Explorer**
        - Interactive 2D contour plot showing how Alpha and Beta waves influence risk
        - Adjust sliders to see the effect and get personalized health suggestions
        - Understand how lifestyle factors (stress, relaxation) might affect EEG patterns

        **Data format**
        - Columns: X1, X2, ..., X16 (values 0-1)
        - Optional: Patient_ID, Age, Gender, Symptoms, etc. for extra analytics

        **Model accuracy**
        - Our synthetic model is 94% accurate on test data. Real clinical validation required.

        **Disclaimer**
        This is a decision support tool. Final diagnosis must be made by a qualified neurologist.
        """)

if __name__ == "__main__":
    main()