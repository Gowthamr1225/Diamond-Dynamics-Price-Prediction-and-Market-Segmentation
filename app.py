import streamlit as st
import numpy as np
import pandas as pd
import pickle

st.set_page_config(page_title="Diamond Dynamics Dashboard", page_icon="💎", layout="wide")

@st.cache_resource
def load_resources():
    reg_model = pickle.load(open('best_regression_model.pkl', 'rb'))
    kmeans = pickle.load(open('kmeans_clustering_model.pkl', 'rb'))
    scaler_reg = pickle.load(open('scaler.pkl', 'rb'))
    scaler_cluster = pickle.load(open('scaler_cluster.pkl', 'rb'))
    return reg_model, kmeans, scaler_reg, scaler_cluster

try:
    reg_model, kmeans, scaler_reg, scaler_cluster = load_resources()
except FileNotFoundError:
    st.error("⚠️ Missing model files. Run the Jupyter Notebook pipeline first.")
    st.stop()

st.title("💎 Diamond Dynamics: Valuation & Segmentation Hub")
st.markdown("---")

if 'history' not in st.session_state:
    st.session_state.history = pd.DataFrame(columns=['Carat', 'Volume', 'Cut', 'Color', 'Clarity', 'Estimated_Value_INR', 'Market_Segment'])

st.sidebar.header("Asset Specifications")
carat = st.sidebar.number_input("Carat Weight", min_value=0.1, max_value=5.0, value=0.70, step=0.01)

cut_map = {"Fair": 0, "Good": 1, "Very Good": 2, "Premium": 3, "Ideal": 4}
cut_input = st.sidebar.selectbox("Cut Grade", list(cut_map.keys()), index=4)

color_map = {"J": 0, "I": 1, "H": 2, "G": 3, "F": 4, "E": 5, "D": 6}
color_input = st.sidebar.selectbox("Color Grade", list(color_map.keys()), index=3)

clarity_map = {"I1": 0, "SI2": 1, "SI1": 2, "VS2": 3, "VS1": 4, "VVS2": 5, "VVS1": 6, "IF": 7}
clarity_input = st.sidebar.selectbox("Clarity Grade", list(clarity_map.keys()), index=4)

x = st.sidebar.number_input("Length (x) mm", min_value=0.1, max_value=15.0, value=5.7, step=0.1)
y = st.sidebar.number_input("Width (y) mm", min_value=0.1, max_value=15.0, value=5.7, step=0.1)
z = st.sidebar.number_input("Depth (z) mm", min_value=0.1, max_value=15.0, value=3.5, step=0.1)
depth = st.sidebar.number_input("Total Depth %", min_value=40.0, max_value=80.0, value=61.5)
table = st.sidebar.number_input("Table %", min_value=40.0, max_value=95.0, value=57.0)

if st.sidebar.button("Execute Analysis", type="primary"):
    volume = x * y * z
    cut_enc = cut_map[cut_input]
    color_enc = color_map[color_input]
    clarity_enc = clarity_map[clarity_input]
    
    raw_features = np.array([[carat, volume, cut_enc, color_enc, clarity_enc, depth, table]])
    
    reg_input_scaled = scaler_reg.transform(raw_features)
    cluster_input_scaled = scaler_cluster.transform(raw_features)
    
    predicted_price = reg_model.predict(reg_input_scaled)[0]
    cluster_id = kmeans.predict(cluster_input_scaled)[0]
    
    segment_names = {0: "Affordable Small Diamonds", 1: "Mid-range Balanced Diamonds", 2: "Premium Heavy Diamonds"}
    assigned_segment = segment_names.get(cluster_id, "Unclassified")
    
    col1, col2 = st.columns(2)
    with col1:
        st.success("### Asset Valuation")
        st.metric(label="Estimated Market Price", value=f"₹ {predicted_price:,.2f} INR")
    with col2:
        st.info("### Market Classification")
        st.metric(label="Automated Segment", value=assigned_segment)
        
    new_record = pd.DataFrame([{'Carat': carat, 'Volume': round(volume, 2), 'Cut': cut_input, 'Color': color_input, 'Clarity': clarity_input, 'Estimated_Value_INR': round(predicted_price, 2), 'Market_Segment': assigned_segment}])
    st.session_state.history = pd.concat([st.session_state.history, new_record], ignore_index=True)

if not st.session_state.history.empty:
    st.markdown("### 📊 Session Analysis History")
    st.dataframe(st.session_state.history, use_container_width=True)
    st.download_button(label="📥 Download History (CSV)", data=st.session_state.history.to_csv(index=False).encode('utf-8'), file_name='valuation_history.csv', mime='text/csv')