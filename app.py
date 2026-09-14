import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
from pathlib import Path
import sys
import os
import re
from PIL import Image

# ---------------------------------------------------------
# 0. PAGE CONFIGURATION & PATHS
# ---------------------------------------------------------
st.set_page_config(
    page_title="PMU Load Forecasting", 
    layout="wide", 
    page_icon=Image.open("img/labspot_logo.png")
)

# Ensure the 'src' module can be found by joblib when loading custom classes
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

# Define paths based on the Cookiecutter project structure
DATA_PATH = Path("data/processed/master_df.parquet")
MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")
IMG_PATH = Path("img/system_diagram.png") 

# ---------------------------------------------------------
# 1. DATA LOADING FUNCTIONS (CACHED FOR PERFORMANCE)
# ---------------------------------------------------------
@st.cache_data
def load_data():
    """Loads the master dataframe to extract physics and temporal index."""
    if DATA_PATH.exists():
        return pd.read_parquet(DATA_PATH)
    return None

@st.cache_resource
def load_models():
    """Loads the trained ML models (.joblib) and their metrics."""
    loaded_models = {}
    if MODELS_DIR.exists():
        for file in MODELS_DIR.glob("*.joblib"):
            try:
                model_instance = joblib.load(file)
                # Clean the name for UI display
                model_name = file.stem.replace('_full_model', '').replace('_P_TOTAL', '')
                loaded_models[model_name] = model_instance
            except Exception as e:
                st.error(f"Error loading {file.name}: {e}")
    return loaded_models

@st.cache_data
def load_reports():
    """Loads the Stress Test results (IEEE C37.118.1)."""
    df_precision = pd.DataFrame()
    df_accuracy = pd.DataFrame()
    
    prec_file = REPORTS_DIR / 'results_precision_IEEE_C371181.csv'
    acc_file = REPORTS_DIR / 'results_accuracy_IEEE_C371181.csv'
    
    if prec_file.exists():
        df_precision = pd.read_csv(prec_file)
    if acc_file.exists():
        df_accuracy = pd.read_csv(acc_file)
        
    return df_precision, df_accuracy

# Execute loading functions
master_df = load_data()
models_dict = load_models()
df_precision, df_accuracy = load_reports()

# ---------------------------------------------------------
# 2. DASHBOARD INTERFACE & STORYTELLING
# ---------------------------------------------------------
st.title("Low-Voltage PMU Load Forecasting")
st.markdown("""
- **Author:** Eduardo Borgonha Lopes, B.Sc. Student in Electrical Engineering
- **Advisor:** Prof. Miguel Moreto, Ph.D.
""")

# Creating the 4 main Tabs for logical storytelling
tab1, tab2, tab3, tab4 = st.tabs([
    "1. Project Overview",
    "2. Predictive Performance", 
    "3. Spatial Feature Importance", 
    "4. Stress Test"
])

# =========================================================
# TAB 1: THE PHYSICS (Problem Setup & EDA)
# =========================================================
with tab1:
    
    # --- Top Section: Logos and Context ---
    col_text, col_logos = st.columns([3, 1])
    
    with col_text:
        st.markdown("""
        ### Project Overview:

        Electrical distribution systems are undergoing a structural transition, shifting from a passive and unidirectional paradigm to Active Distribution Networks. This transformation is driven by the large-scale integration of Distributed Energy Resources (DERs), including intermittent renewable generation and electric vehicles, which drastically alter the system's electrical dynamics and render traditional deterministic approaches highly complex. 

        In this scenario of high volatility, short-term load forecasting emerges as an indispensable operational tool. Concurrently, Phasor Measurement Units (PMUs) are being progressively incorporated into distribution systems, providing high-resolution, synchronized measurements of voltage and current phasors.

        #### Objectives and Methodology

        This project investigates the viability and efficacy of machine learning algorithms for short-term (1h) load forecasting utilizing exclusively low-voltage phasor data. 

        The methodological framework encompasses:
        *   **Data Simulation:** Generation of synthetic operational data via OpenDSS using the SMART-DS dataset.
        *   **Feature Engineering:** Dimensionality reduction using symmetrical components, cyclical temporal encoding (sine/cosine), and the application of temporal lags.
        *   **Predictive Modeling:** Training and hyperparameter tuning of baseline and advanced regressors, including Multiple Linear Regression, Support Vector Regression (SVR), Random Forest, and XGBoost.

        #### Resilience and Stress Testing

        A critical component of this study is the evaluation of model robustness against inherent instrumental uncertainties. A stress-test orchestrator was developed to inject stochastic phasor noise into the test dataset. This degradation model couples the von Mises distribution (for magnitude error modulation) with a uniform distribution (for angular displacement), strictly simulating the Total Vector Error (TVE) limits stipulated by the IEEE C37.118.1 standard.

        #### Key Findings

        The results demonstrate the predictive superiority of tree-based ensembles. Under ideal conditions, the XGBoost algorithm achieved the highest accuracy. Most notably, under the stress test, XGBoost exhibited significant resilience, maintaining reliable load predictions even when subjected to severe data degradation and systematic bias, whereas hyperplane-based methods suffered immediate performance collapse.
        """)
        
    with col_logos:
        ufsc_logo = Path("img/ufsc_logo.png")
        labspot_logo = Path("img/labspot_logo.png")
        
        st.info("🏛️ **UFSC** - Federal University of Santa Catarina")
        if ufsc_logo.exists(): st.markdown(
        """
        <div style="display: flex; justify-content: center;">
            <img src="https://upload.wikimedia.org/wikipedia/commons/6/6f/Brasao_UFSC_vertical_extenso.svg?utm_source=en.wikipedia.org&utm_campaign=index&utm_content=original" width="200">
        </div> 

        ###
        """,
        unsafe_allow_html=True
    )
            
        st.success("🔬 **LABSPOT** - Power Systems Laboratory")
        if labspot_logo.exists(): st.markdown(
        """
        <div style="display: flex; justify-content: center;">
            <img src="https://labspot.paginas.ufsc.br/files/2018/10/cropped-Imagem2.png" width="200">
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("---")
    
    # --- Middle Section: The Unifilar Diagram ---
    st.subheader("System Topology")
    if IMG_PATH.exists():
        # This invisible column structure centers the image and prevents it from getting massively distorted on wide screens
        _, col_img, _ = st.columns([1, 4, 1])
        with col_img:
            st.image(Image.open(IMG_PATH), caption="Low-Voltage Active Distribution Network with PMU Placements", use_container_width=True)
    else:
        st.warning(f"Diagram image not found at `{IMG_PATH}`. Please place your unifilar diagram there.")

    st.markdown("---")

    # --- Bottom Section: Physical Analysis ---
    if master_df is not None:
        st.subheader("Physical Analysis & Operational Boundaries")
        
        # 1. Top KPIs
        col1, col2, col3 = st.columns(3)
        p_max = master_df['P_TOTAL'].max()
        p_min = master_df['P_TOTAL'].min()
        
        v_cols = [col for col in master_df.columns if col.startswith('V_') and col != 'V_ref' and 'Angle' not in col]
        v_max = master_df[v_cols].max().max() if v_cols else 1.0
        
        col1.metric("Peak Consumption", f"{p_max:,.2f} kW")
        col2.metric("Max Reverse Flow", f"{p_min:,.2f} kW")
        col3.metric("Max Voltage", f"{v_max:.4f} PU")
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # 2. Charts (Duck Curve and Voltage Rise)
        fig_col1, fig_col2 = st.columns(2)
        
        with fig_col1:
            st.markdown("#### Duck Curve")
            # Calculating the average daily profile
            duck_curve = master_df.groupby(master_df.index.hour)['P_TOTAL'].mean().reset_index()
            fig_duck = px.line(
                duck_curve, x='P_TOTAL', y='P_TOTAL', 
                labels={'x': 'Hour of the Day', 'P_TOTAL': 'Average Power (kW)'},
                markers=True
            )
            fig_duck.update_xaxes(tickmode='linear', dtick=2, range=[0, 23])
            fig_duck.data[0].x = duck_curve.index
            # Highlighting the solar generation zone (10 AM to 2 PM)
            fig_duck.add_vrect(x0=10, x1=14, fillcolor="orange", opacity=0.2, layer="below", line_width=0, annotation_text="Solar Peak")
            st.plotly_chart(fig_duck, use_container_width=True)
            
        with fig_col2:
            st.markdown("#### Scatter Plot |V| x P")
            if v_cols:
                default_idx = v_cols.index('V_p13udt18508lv') if 'V_p13udt18508lv' in v_cols else 0
                selected_bus = st.selectbox("Select Low-Voltage Bus for Scatter Plot:", v_cols, index=default_idx)
                
                # Downsampling for browser performance (max 5000 points)
                scatter_df = master_df[['P_TOTAL', selected_bus, 'V_ref']].dropna().sample(n=min(5000, len(master_df)), random_state=42)
                
                fig_vr = px.scatter(
                    scatter_df, x='P_TOTAL', y=selected_bus, opacity=0.3,
                    color_discrete_sequence=['teal'],
                    labels={'P_TOTAL': 'Total Active Power (kW)', selected_bus: 'Voltage Magnitude (PU)'}
                )
                fig_vr.add_vline(x=0, line_dash="dash", line_color="red", annotation_text="Zero Power Boundary")
                fig_vr.add_hline(y=scatter_df['V_ref'].mean(), line_dash="dash", line_color="orange", annotation_text="Avg Substation V_ref")
                st.plotly_chart(fig_vr, use_container_width=True)
            else:
                st.warning("No voltage columns found in the dataset.")
    else:
        st.warning("Dataset not found. Please place `master_df.parquet` in `data/processed/`.")

# =========================================================
# TAB 2: TEMPORAL FORECASTING (Diagnostics & Results)
# =========================================================
with tab2:
    st.header("Forecasting Performance Evaluation")
    
    if models_dict and master_df is not None:
        
        # We extract the test dates from the master dataframe by aligning the length of y_test
        sample_model = list(models_dict.values())[0]
        test_size = len(sample_model.y_test)
        test_dates = master_df.index[-test_size:] 
        
        # --- UI Controls ---
        col_model, col_date = st.columns([1, 2])
        with col_model:
            selected_model_name = st.selectbox("Select Model:", list(models_dict.keys()))
            selected_model = models_dict[selected_model_name]
            
        with col_date:
            # Slider to focus on a specific time window
            start_date = test_dates.min().date()
            end_date = test_dates.max().date()
            date_range = st.slider(
                "Select Time Window (Test Set: 2018):", 
                min_value=start_date, max_value=end_date, 
                value=(start_date, start_date + pd.Timedelta(days=7))
            )
            
        # --- 1. Top Leaderboard ---
        st.subheader("Leaderboard")
        metrics_list = []
        for name, mod in models_dict.items():
            row = {'Model': name}
            row.update(mod.performance_metrics)
            metrics_list.append(row)
            
        df_metrics = pd.DataFrame(metrics_list)
        if 'Test_RMSE' in df_metrics.columns:
            df_metrics = df_metrics.sort_values(by='Test_RMSE')
            st.dataframe(df_metrics.style.highlight_min(subset=['Test_RMSE', 'Test_MAE'], color='lightgreen'), use_container_width=True)

        # --- 2. Interactive Time Series ---
        st.subheader("Time Series: Truth vs. Forecast")
        
        # Assembling temporary DataFrame for Plotly
        df_plot = pd.DataFrame({
            'Date': test_dates,
            'Actual Power (kW)': selected_model.y_test,
            'Predicted Power (kW)': selected_model.y_pred
        })
        
        # Applying the date slider filter
        mask = (df_plot['Date'].dt.date >= date_range[0]) & (df_plot['Date'].dt.date <= date_range[1])
        df_plot_filtered = df_plot.loc[mask]
        
        fig_ts = go.Figure()
        fig_ts.add_trace(go.Scatter(x=df_plot_filtered['Date'], y=df_plot_filtered['Actual Power (kW)'], mode='lines', name='Actual', line=dict(color='royalblue', width=2)))
        fig_ts.add_trace(go.Scatter(x=df_plot_filtered['Date'], y=df_plot_filtered['Predicted Power (kW)'], mode='lines', name=f'Predicted ({selected_model_name})', line=dict(color='darkorange', width=2, dash='dot')))
        
        fig_ts.update_layout(hovermode="x unified", legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
        st.plotly_chart(fig_ts, use_container_width=True)
        
        st.markdown("---")
        
        # --- 3. Model Diagnostics (Residuals and Feature Importance) ---
        st.subheader("Error Distribution")
        col_diag1, col_diag2 = st.columns(2)
        
        # Build residual dataframe once to share between both plots
        if selected_model.residuals is not None:
            df_res = pd.DataFrame({'Predicted (kW)': selected_model.y_pred, 'Residual Error (kW)': selected_model.residuals})
            # Downsample for the scatter plot to maintain browser performance, keep full for histogram
            if len(df_res) > 3000:
                df_res_plot = df_res.sample(n=3000, random_state=42)
            else:
                df_res_plot = df_res
        else:
            df_res = None
            df_res_plot = None

        with col_diag1:
            st.markdown(f"**Residual Analysis ({selected_model_name})**")
            st.caption("Checks for systematic errors (Bias vs. Variance) across the load profile.")
            if df_res_plot is not None:
                fig_res = px.scatter(df_res_plot, x='Predicted (kW)', y='Residual Error (kW)', opacity=0.3, color_discrete_sequence=['purple'])
                fig_res.add_hline(y=0, line_dash="dash", line_color="red", line_width=2)
                st.plotly_chart(fig_res, use_container_width=True)
            else:
                st.info("No residuals found for this model.")
                
        with col_diag2:
            st.markdown(f"**Error Distribution ({selected_model_name})**")
            st.caption("A Normal (Gaussian) distribution centered at zero indicates unbiased predictions.")
            if df_res is not None:
                fig_hist = px.histogram(
                    df_res, 
                    x='Residual Error (kW)', 
                    nbins=50, 
                    opacity=0.75, 
                    color_discrete_sequence=['royalblue']
                )
                fig_hist.add_vline(x=0, line_dash="dash", line_color="red", line_width=2)
                fig_hist.update_layout(yaxis_title="Frequency", xaxis_title="Residual Error (kW)")
                st.plotly_chart(fig_hist, use_container_width=True)
            else:
                st.info("No residuals found for this model.")

    else:
        st.warning("Models not found in the `models/` directory. Run the training notebook first.")

# =========================================================
# TAB 3: SPATIAL IMPORTANCE (Digital Twin Mapping)
# =========================================================
with tab3:
    st.header("Spatial Feature Importance Mapping")
    st.markdown("""
     
    Explicar mapa de calor das features mais utilizadas

    """)
    
    if models_dict:
        selected_model_map = st.selectbox("Select Model for Spatial Analysis:", list(models_dict.keys()), key='map_model')
        model = models_dict[selected_model_map]
        
        # 1. Feature Importance Extraction per Bus
        df_imp = model.training_metrics.get('feature_importances')
        
        if df_imp is not None:
            # Helper function to extract the clean bus name from complex feature names (like lag_4_V_p13udt18527lv)
            def extract_bus(feat_name):
                match = re.search(r'p13\w+', feat_name)
                return match.group(0) if match else None
                
            df_imp['Bus'] = df_imp['Feature'].apply(extract_bus)
            
            # Aggregate importance: Summing Voltage, Angle, and all Lags for each specific bus
            bus_importance = df_imp.groupby('Bus')['Importancia'].sum().reset_index()
            # Normalize to 0-100 scale for plotting
            bus_importance['Importance_Norm'] = (bus_importance['Importancia'] / bus_importance['Importancia'].max()) * 100
            
            # 2. Coordinate Dictionary mapped to system_diagram.png pixels
            pmu_coords = {
                'p13udt18527lv': (180, 666),
                'p13udt17970lv': (350, 620),
                'p13udt17971lv': (600, 638),
                'p13udt18196lv': (500, 470),
                'p13udt18972lv': (170, 387),
                'p13udt18185lv': (342, 308),
                'p13udt923lv':   (93, 543),
                'p13udt13170lv': (334, 478),
                'p13udt18499lv': (804, 183),
                'p13udt13199lv': (315, 362),
                'p13udt13208lv': (486, 304),
                'p13udt13151lv': (428, 626),
                'p13udt13139lv': (490, 762),
                'p13udt18493lv': (616, 744),
                'p13udt18508lv': (633, 195),
                'p13udt17504lv': (857, 850),
                'p13udt13169lv': (640, 477),
                'p13udt13243lv': (1058, 147),
                'p13udt13053lv': (1009, 729)
            }
            
            # Merging pixel coordinates with the algorithmic importance
            map_data = []
            for _, row in bus_importance.iterrows():
                bus = row['Bus']
                if bus in pmu_coords:
                    x, y = pmu_coords[bus]
                    map_data.append({'Bus': bus, 'X': x, 'Y': y, 'Importance': row['Importance_Norm']})
            
            df_map = pd.DataFrame(map_data)
            
            # 3. Plotting with Plotly using Image Background (Robust Method)
            if IMG_PATH.exists():
                img = Image.open(IMG_PATH)
                
                if not df_map.empty:
                    # STRICT SIZE CONTROL: Map importance [min, max] strictly to bubble diameters [15px, 70px]
                    min_imp = df_map['Importance'].min()
                    max_imp = df_map['Importance'].max()
                    df_map['Bubble_Size'] = np.interp(df_map['Importance'], (min_imp, max_imp), (15, 70))
                    
                    # Create a 2-column layout for Map and Bar Chart
                    col_map, col_bar = st.columns([2, 1])
                    
                    with col_map:
                        st.markdown("#### Heatmap")
                        # Using px.imshow guarantees the image defines the coordinate system boundaries
                        fig_map = px.imshow(img)
                        
                        # Overlaying the Bubble Heatmap
                        fig_map.add_scatter(
                            x=df_map['X'], 
                            y=df_map['Y'], 
                            mode='markers',
                            marker=dict(
                                size=df_map['Bubble_Size'], 
                                sizemode='diameter', 
                                color=df_map['Importance'], 
                                colorscale='Plasma', 
                                showscale=True,
                                colorbar=dict(title="Relevance (%)"), # Título movido para a escala correta
                                opacity=0.9,
                                line=dict(color='white', width=2)
                            ),
                            hoverinfo='text',
                            hovertext=df_map['Bus'] + "<br>Relevance: " + df_map['Importance'].round(1).astype(str) + "%",
                            name="PMU Relevance"
                        )
                        
                        # Layout cleanup
                        fig_map.update_layout(
                            coloraxis_showscale=False, # FORÇA A OCULTAÇÃO DA ESCALA FANTASMA DA IMAGEM
                            height=700, 
                            margin=dict(l=0, r=0, t=30, b=0),
                            plot_bgcolor='rgba(0,0,0,0)',
                            paper_bgcolor='rgba(0,0,0,0)'
                        )
                        fig_map.update_xaxes(visible=False)
                        fig_map.update_yaxes(visible=False)
                        
                        st.plotly_chart(fig_map, use_container_width=True)
                        
                    with col_bar:
                        st.markdown("#### Top 15 Raw Features")
                        st.caption("Algorithmic view (Lags & Angles)")
                        
                        # Use the original df_imp from the top of the tab
                        df_imp_top = df_imp.head(15).sort_values(by='Importancia', ascending=True)
                        fig_bar = px.bar(
                            df_imp_top, 
                            x='Importancia', 
                            y='Feature', 
                            orientation='h',
                            color='Importancia', 
                            color_continuous_scale='Plasma'
                        )
                        fig_bar.update_layout(
                            coloraxis_showscale=False, 
                            yaxis_title="", 
                            xaxis_title="Importance Score",
                            height=700,
                            margin=dict(l=0, r=0, t=30, b=0)
                        )
                        st.plotly_chart(fig_bar, use_container_width=True)

                else:
                    st.info("No matching bus coordinates found. Ensure the dictionary keys match the feature names.")
            else:
                st.warning(f"Image not found at `{IMG_PATH}`. Please upload your unifilar diagram.")
        else:
            st.warning("Selected model does not have computed feature importances.")

# =========================================================
# TAB 4: STRESS TEST (IEEE C37.118.1 Degradation)
# =========================================================
with tab4:
    st.header("Model Resilience under PMU Uncertainty")
    st.markdown("""
    Evaluation of the models subjected to synthetic noise based on the **IEEE C37.118.1** standard.
    """)
    
    if not df_precision.empty and not df_accuracy.empty:
        col_st1, col_st2 = st.columns(2)
        
        with col_st1:
            st.markdown("#### Precision Test (Von Mises Dispersion)")
            st.caption("Lower Kappa ($\kappa$) means higher angular noise dispersion.")
            
            fig_prec = px.line(df_precision, x='Stress_Value', y='Test_RMSE', color='Model', markers=True)
            # Kappa behaves inversely: smaller kappa = worse noise. Reverse the X-axis to show degradation left-to-right.
            fig_prec.update_xaxes(autorange="reversed") 
            fig_prec.update_layout(xaxis_title="Kappa (Concentration Parameter)", yaxis_title="RMSE (kW)")
            st.plotly_chart(fig_prec, use_container_width=True)
            
        with col_st2:
            st.markdown("#### Accuracy Test (Systematic Phase Shift)")
            st.caption("Increasing Mu ($\mu$) simulates synchronization loss bias.")
            
            fig_acc = px.line(df_accuracy, x='Stress_Value', y='Test_RMSE', color='Model', markers=True)
            fig_acc.update_layout(xaxis_title="Mu (Phase Shift %)", yaxis_title="RMSE (kW)")
            st.plotly_chart(fig_acc, use_container_width=True)
            
    else:
        st.warning("Stress Test CSV results not found in the `reports/` folder.")

st.markdown("---")
st.caption("Developed by Eduardo Borgonha Lopes | LABSPOT (UFSC).")

#python3 run -m streamlit app.py