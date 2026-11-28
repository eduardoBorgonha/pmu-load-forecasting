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

# Paths are relative to the repository root (run the app from the root folder)
DATA_PATH = Path("data/processed/master_df.parquet")
MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")
IMG_PATH = Path("img/system_diagram.png") 

# ---------------------------------------------------------
# 1. DATA LOADING FUNCTIONS (CACHED FOR PERFORMANCE)
# ---------------------------------------------------------
@st.cache_data
def load_data():
    """Loads the master dataframe (target, bus voltages and time index)."""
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
    """Loads the stress test results (CSV files exported by notebook 04)."""
    df_precision = pd.DataFrame()
    df_accuracy = pd.DataFrame()
    df_bias = pd.DataFrame()
    
    prec_file = REPORTS_DIR / 'results_precision_IEEE_C371181.csv'
    acc_file = REPORTS_DIR / 'results_accuracy_IEEE_C371181.csv'
    bias_file = REPORTS_DIR / 'results_reference_angle_bias.csv'
    
    if prec_file.exists():
        df_precision = pd.read_csv(prec_file)
    if acc_file.exists():
        df_accuracy = pd.read_csv(acc_file)
    if bias_file.exists():
        df_bias = pd.read_csv(bias_file)
        
    return df_precision, df_accuracy, df_bias

# Execute loading functions
master_df = load_data()
models_dict = load_models()
df_precision, df_accuracy, df_bias = load_reports()

# ---------------------------------------------------------
# 2. DASHBOARD INTERFACE
# ---------------------------------------------------------
st.title("Low-Voltage PMU Load Forecasting")
st.markdown("""
- **Author:** Eduardo Borgonha Lopes, B.Sc. Student in Electrical Engineering
- **Advisor:** Prof. Miguel Moreto, Ph.D.
""")

tab1, tab2, tab3, tab4 = st.tabs([
    "1. Project Overview",
    "2. Predictive Performance",
    "3. Feature Importance by Bus",
    "4. Sensitivity to Measurement Errors"
])

# =========================================================
# TAB 1: PROJECT OVERVIEW (problem setup and dataset)
# =========================================================
with tab1:
    
    # --- Top Section: Logos and Context ---
    col_text, col_logos = st.columns([3, 1])
    
    with col_text:
        st.markdown("""
        ### Project Overview

        This project explores whether the net active power at the head of a distribution feeder with photovoltaic (PV) generation can be forecast one hour ahead using only voltage phasors measured at low-voltage (LV) buses, together with calendar information. It was developed as an undergraduate research project (Iniciação Científica) at LABSPOT/UFSC.

        #### Data and Methodology

        *   **Data:** quasi-static time-series power flow simulations (OpenDSS, 15-min time step, 2016–2018) of one SMART-DS feeder, scenario with medium PV penetration and no batteries. The simulated bus voltages are used as noise-free synchrophasor measurements.
        *   **Features:** for each of the 19 LV buses, the positive-sequence voltage (three-phase buses) or the line-to-line voltage (split-phase buses) in p.u., and its angle relative to the medium-voltage bus at the feeder head; both lagged by 1 h and 1 h 15 min. Sine/cosine encodings of hour, weekday and month are added.
        *   **Models:** Linear Regression, Linear SVR, Random Forest and XGBoost, trained on 2016–2017 and evaluated on 2018. A 1-hour persistence forecast, which uses the measured feeder-head power instead of phasors, is included as a naive reference.

        #### Sensitivity to Measurement Errors

        The trained models are also evaluated on test data in which errors are added to the raw voltage phasors before the features are computed, with a Total Vector Error (TVE) of at most 1 %, the steady-state limit of IEEE C37.118.1. Two tests use zero-mean random errors on all phasors; a third test applies a constant angle offset to the reference PMU (systematic error). See tab 4.

        #### Scope and Limitations

        *   All results come from a single simulated feeder.
        *   The angle reference is a medium-voltage bus at the feeder head.
        *   In the random-error tests, each level uses a single noise realization.
        *   The only systematic error tested is an angle offset at the reference PMU.
        """)
        
    with col_logos:
        ufsc_logo = Path("img/ufsc_logo.png")
        labspot_logo = Path("img/labspot_logo.png")
        
        st.info("**UFSC** - Federal University of Santa Catarina")
        if ufsc_logo.exists(): st.markdown(
        """
        <div style="display: flex; justify-content: center;">
            <img src="https://upload.wikimedia.org/wikipedia/commons/6/6f/Brasao_UFSC_vertical_extenso.svg?utm_source=en.wikipedia.org&utm_campaign=index&utm_content=original" width="200">
        </div> 

        ###
        """,
        unsafe_allow_html=True
    )
            
        st.success("**LABSPOT** - Power Systems Laboratory")
        if labspot_logo.exists(): st.markdown(
        """
        <div style="display: flex; justify-content: center;">
            <img src="https://labspot.paginas.ufsc.br/files/2018/10/cropped-Imagem2.png" width="200">
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("---")
    
    # --- Middle Section: Feeder diagram ---
    st.subheader("Feeder Topology")
    if IMG_PATH.exists():
        # Side columns center the image on wide screens
        _, col_img, _ = st.columns([1, 4, 1])
        with col_img:
            st.image(Image.open(IMG_PATH), caption="Simulated SMART-DS feeder and location of the LV measurement points", use_container_width=True)
    else:
        st.warning(f"Diagram image not found at `{IMG_PATH}`.")

    st.markdown("---")

    # --- Bottom Section: Dataset overview (all years, 2016-2018) ---
    if master_df is not None:
        st.subheader("Dataset Overview (2016–2018)")
        
        # 1. Top KPIs
        col1, col2, col3 = st.columns(3)
        p_max = master_df['P_TOTAL'].max()
        p_min = master_df['P_TOTAL'].min()
        
        v_cols = [col for col in master_df.columns if col.startswith('V_') and col != 'V_ref' and 'Angle' not in col]
        v_max = master_df[v_cols].max().max() if v_cols else 1.0
        
        col1.metric("Maximum Net Load", f"{p_max:,.2f} kW")
        col2.metric("Minimum Net Load", f"{p_min:,.2f} kW")
        col3.metric("Maximum Bus Voltage", f"{v_max:.4f} PU")

        st.markdown("<br>", unsafe_allow_html=True)

        # 2. Charts (average daily profile and |V| x P)
        fig_col1, fig_col2 = st.columns(2)

        with fig_col1:
            st.markdown("#### Average Daily Profile")
            # Average net load per hour of the day
            duck_curve = master_df.groupby(master_df.index.hour)['P_TOTAL'].mean().reset_index()
            fig_duck = px.line(
                duck_curve, x='P_TOTAL', y='P_TOTAL', 
                labels={'x': 'Hour of the Day', 'P_TOTAL': 'Average Power (kW)'},
                markers=True
            )
            fig_duck.update_xaxes(tickmode='linear', dtick=2, range=[0, 23])
            fig_duck.data[0].x = duck_curve.index
            # Shaded band: approximate hours of highest PV output (10 h to 14 h)
            fig_duck.add_vrect(x0=10, x1=14, fillcolor="orange", opacity=0.2, layer="below", line_width=0, annotation_text="Approx. PV peak")
            st.plotly_chart(fig_duck, use_container_width=True)
            
        with fig_col2:
            st.markdown("#### Bus Voltage Magnitude vs. Feeder Net Load")
            if v_cols:
                default_idx = v_cols.index('V_p13udt18508lv') if 'V_p13udt18508lv' in v_cols else 0
                selected_bus = st.selectbox("Select Bus:", v_cols, index=default_idx)
                
                # Downsampling for browser performance (max 5000 points)
                scatter_df = master_df[['P_TOTAL', selected_bus, 'V_ref']].dropna().sample(n=min(5000, len(master_df)), random_state=42)
                
                fig_vr = px.scatter(
                    scatter_df, x='P_TOTAL', y=selected_bus, opacity=0.3,
                    color_discrete_sequence=['teal'],
                    labels={'P_TOTAL': 'Feeder Net Active Power (kW)', selected_bus: 'Voltage Magnitude (PU)'}
                )
                fig_vr.add_vline(x=0, line_dash="dash", line_color="red", annotation_text="P = 0")
                fig_vr.add_hline(y=scatter_df['V_ref'].mean(), line_dash="dash", line_color="orange", annotation_text="Mean V_ref (feeder head)")
                st.plotly_chart(fig_vr, use_container_width=True)
            else:
                st.warning("No voltage columns found in the dataset.")
    else:
        st.warning("Dataset not found. Please place `master_df.parquet` in `data/processed/`.")

# =========================================================
# TAB 2: FORECASTING RESULTS (test set: 2018)
# =========================================================
with tab2:
    st.header("Forecasting Performance on the Test Set (2018)")
    st.caption("1-hour-ahead forecast of the feeder net active power. Metrics computed on noise-free test data. "
               "Test_MAPE is a fraction (0.058 = 5.8 %). Persistence_1h is the naive reference P(t) = P(t − 1 h).")

    if models_dict and master_df is not None:

        # The test set is the last part of the series: recover its dates from the length of y_test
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
        st.subheader("Time Series: Actual vs. Forecast")
        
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
        
        # --- 3. Residuals ---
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
            st.caption("Residual = actual − predicted, plotted against the predicted value (random sample of 3000 points).")
            if df_res_plot is not None:
                fig_res = px.scatter(df_res_plot, x='Predicted (kW)', y='Residual Error (kW)', opacity=0.3, color_discrete_sequence=['purple'])
                fig_res.add_hline(y=0, line_dash="dash", line_color="red", line_width=2)
                st.plotly_chart(fig_res, use_container_width=True)
            else:
                st.info("No residuals found for this model.")
                
        with col_diag2:
            st.markdown(f"**Error Distribution ({selected_model_name})**")
            st.caption("Histogram of all test residuals. A shift of the distribution away from zero indicates an average bias on the test year.")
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
# TAB 3: FEATURE IMPORTANCE BY BUS
# =========================================================
with tab3:
    st.header("Feature Importance by Bus")
    st.markdown("""
    For each bus, the importances of its features (voltage magnitude and angle, both lags) are summed and
    normalized by the largest bus total (100 %). Tree-based models use impurity-based importance; linear models
    use the absolute value of the coefficients on standardized features. These values describe how each trained
    model uses its inputs: they are not comparable across model types and do not imply a causal relationship.
    Bus positions on the diagram were placed manually.
    """)

    if models_dict:
        # Only models with feature importances (the persistence reference has none)
        models_with_imp = [k for k, m in models_dict.items() if m.training_metrics.get('feature_importances') is not None]
        selected_model_map = st.selectbox("Select Model:", models_with_imp, key='map_model')
        model = models_dict[selected_model_map]
        
        # 1. Feature importances stored in the trained model
        df_imp = model.training_metrics.get('feature_importances')

        if df_imp is not None:
            # Extract the bus name from a feature name (e.g. lag_4_V_p13udt18527lv -> p13udt18527lv)
            def extract_bus(feat_name):
                match = re.search(r'p13\w+', feat_name)
                return match.group(0) if match else None
                
            df_imp['Bus'] = df_imp['Feature'].apply(extract_bus)
            
            # Sum magnitude, angle and all lags for each bus (calendar features have no bus and are dropped)
            bus_importance = df_imp.groupby('Bus')['Importancia'].sum().reset_index()
            # Normalize by the largest bus total (0-100)
            bus_importance['Importance_Norm'] = (bus_importance['Importancia'] / bus_importance['Importancia'].max()) * 100

            # 2. Bus positions in pixels of img/system_diagram.png (placed manually)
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
            
            # Join pixel coordinates and bus importance
            map_data = []
            for _, row in bus_importance.iterrows():
                bus = row['Bus']
                if bus in pmu_coords:
                    x, y = pmu_coords[bus]
                    map_data.append({'Bus': bus, 'X': x, 'Y': y, 'Importance': row['Importance_Norm']})
            
            df_map = pd.DataFrame(map_data)
            
            # 3. Plot the bubbles over the diagram image
            if IMG_PATH.exists():
                img = Image.open(IMG_PATH)

                if not df_map.empty:
                    # Map importance [min, max] linearly to bubble diameters [15 px, 70 px]
                    min_imp = df_map['Importance'].min()
                    max_imp = df_map['Importance'].max()
                    df_map['Bubble_Size'] = np.interp(df_map['Importance'], (min_imp, max_imp), (15, 70))
                    
                    # Two columns: map and bar chart
                    col_map, col_bar = st.columns([2, 1])

                    with col_map:
                        st.markdown("#### Relative Importance by Bus")
                        # px.imshow makes the image pixels the coordinate system of the figure
                        fig_map = px.imshow(img)

                        # Bubbles: size and color proportional to the bus importance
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
                                colorbar=dict(title="Relative importance (%)"),
                                opacity=0.9,
                                line=dict(color='white', width=2)
                            ),
                            hoverinfo='text',
                            hovertext=df_map['Bus'] + "<br>Relative importance: " + df_map['Importance'].round(1).astype(str) + "%",
                            name="Bus importance"
                        )

                        # Layout cleanup
                        fig_map.update_layout(
                            coloraxis_showscale=False, # hide the color scale created by px.imshow for the image
                            height=700, 
                            margin=dict(l=0, r=0, t=30, b=0),
                            plot_bgcolor='rgba(0,0,0,0)',
                            paper_bgcolor='rgba(0,0,0,0)'
                        )
                        fig_map.update_xaxes(visible=False)
                        fig_map.update_yaxes(visible=False)
                        
                        st.plotly_chart(fig_map, use_container_width=True)
                        
                    with col_bar:
                        st.markdown("#### Top 15 Individual Features")
                        st.caption("Before aggregation by bus (includes calendar features)")

                        # Individual features, before aggregation by bus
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
                st.warning(f"Image not found at `{IMG_PATH}`.")
        else:
            st.warning("Selected model does not have computed feature importances.")

# =========================================================
# TAB 4: SENSITIVITY TO MEASUREMENT ERRORS (stress test)
# =========================================================
with tab4:
    st.header("Sensitivity to Simulated Measurement Errors")
    st.markdown(r"""
    The trained models are evaluated on the 2018 test data after errors are added to the raw voltage phasors;
    the features are then recomputed. The target (feeder active power) is kept noise-free.

    **Tests 1 and 2 (random errors):** a random error phasor is added to every raw phasor (all phases, all buses),
    with magnitude $|x|/\pi \cdot \mathrm{TVE_{max}} \cdot |V|$, $x \sim \mathrm{VonMises}(\mu, \kappa)$,
    $\mathrm{TVE_{max}} = 1\,\%$ (steady-state limit of IEEE C37.118.1), and a direction uniform on $[0, 2\pi)$.
    The error is zero-mean: these tests vary the **size** of random errors. One noise realization per level.

    **Test 3 (systematic error):** a constant offset $\theta$ is added to the phase angles of the reference PMU
    (feeder head), e.g. a timing error. All angle features are relative to this PMU, so all of them shift by $\theta$.

    The persistence reference uses the measured feeder-head power, not phasors, so its error is the same at every level.
    """)

    if not df_precision.empty and not df_accuracy.empty:
        col_st1, col_st2 = st.columns(2)

        with col_st1:
            st.markdown(r"#### Test 1 — Error dispersion ($\kappa$ sweep, $\mu = 0$)")
            st.caption("Lower κ spreads the error magnitude over a wider range. "
                       "Mean TVE: κ=16: 0.06 % · κ=8: 0.09 % · κ=4: 0.14 % · κ=2: 0.21 % · κ=1: 0.32 % · κ=0: 0.50 %.")

            fig_prec = px.line(df_precision, x='Stress_Value', y='Test_RMSE', color='Model', markers=True)
            # Smaller kappa = larger errors: reverse the x-axis so the error level grows from left to right
            fig_prec.update_xaxes(autorange="reversed")
            fig_prec.update_layout(xaxis_title="κ (von Mises concentration)", yaxis_title="RMSE (kW)")
            st.plotly_chart(fig_prec, use_container_width=True)

        with col_st2:
            st.markdown(r"#### Test 2 — Error magnitude ($\mu$ sweep, $\kappa = 2$)")
            st.caption("Stress level s maps to µ = (s / 0.05)·π, so 0 → µ = 0 and 0.05 → µ = π. Increasing µ concentrates "
                       "the error magnitude near TVE_max. Mean TVE: 0: 0.21 % · 0.01: 0.27 % · 0.02: 0.42 % · "
                       "0.03: 0.58 % · 0.04: 0.73 % · 0.05: 0.79 %. (Named 'accuracy test' in the code and CSV files.)")

            fig_acc = px.line(df_accuracy, x='Stress_Value', y='Test_RMSE', color='Model', markers=True)
            fig_acc.update_layout(xaxis_title="Stress level s (µ = 20π·s)", yaxis_title="RMSE (kW)")
            st.plotly_chart(fig_acc, use_container_width=True)

        if not df_bias.empty:
            st.markdown(r"#### Test 3 — Angle offset at the reference PMU (systematic error)")
            st.caption("θ = ±0.143°, ±0.286°, ±0.430°, ±0.573° correspond to TVE = 0.25, 0.5, 0.75 and 1 % "
                       "(1 µs of time error ≈ 0.022° at 60 Hz). No random noise is added in this test.")
            fig_bias = px.line(df_bias, x='Stress_Value', y='Test_RMSE', color='Model', markers=True)
            fig_bias.update_layout(xaxis_title="Angle offset θ at the reference PMU (deg)", yaxis_title="RMSE (kW)")
            st.plotly_chart(fig_bias, use_container_width=True)

    else:
        st.warning("Stress test CSV results not found in the `reports/` folder.")

st.markdown("---")
st.caption("Developed by Eduardo Borgonha Lopes | LABSPOT (UFSC).")

# Run from the repository root:  streamlit run app.py