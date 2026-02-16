import streamlit as st
import pandas as pd
import requests
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import numpy as np

# API Configuration
API_URL = "http://localhost:8000"

st.set_page_config(page_title="Autonomous Portfolio Engine", layout="wide")

st.title("🧠 Autonomous Adaptive Portfolio & Risk Engine")
st.markdown("### AI-Driven | Regime-Aware | Volatility-Targeting")

# Sidebar
st.sidebar.header("Configuration")
ticker = st.sidebar.text_input("Ticker Symbol", "SPY")
start_date = st.sidebar.date_input("Start Date", pd.to_datetime("2020-01-01"))
end_date = st.sidebar.date_input("End Date", pd.to_datetime("2023-12-31"))

# Session State Initialization
if 'sim_run' not in st.session_state:
    st.session_state.sim_run = False
if 'data' not in st.session_state:
    st.session_state.data = None

if st.sidebar.button("Run Simulation"):
    
    # Reset crisis state on new run
    st.session_state.crisis_simulated = False
    st.session_state.crisis_msg = ""
    
    with st.spinner("Crunching numbers... Detecting Regimes... Allocating Capital..."):
        try:
            # API Call
            payload = {
                "ticker": ticker,
                "start_date": str(start_date),
                "end_date": str(end_date)
            }
            response = requests.post(f"{API_URL}/backtest", json=payload)
            
            if response.status_code == 200:
                st.session_state.data = response.json()
                st.session_state.sim_run = True
            else:
                st.error(f"API Error: {response.text}")
                st.session_state.sim_run = False

        except Exception as e:
            st.error(f"Connection Error: {e}")
            st.session_state.sim_run = False

# Main Rendering Logic
if st.session_state.sim_run and st.session_state.data:
    data = st.session_state.data
    
    # Process Data
    df_strat = pd.DataFrame(data['data_strategy'])
    df_bench = pd.DataFrame(data['data_benchmark'])
    metrics = data['metrics_strategy']
    
    # Handle date conversion if needed (dict to datetime)
    if 'Date' in df_strat.columns:
        df_strat['Date'] = pd.to_datetime(df_strat['Date'])
    if 'Date' in df_bench.columns:
        df_bench['Date'] = pd.to_datetime(df_bench['Date'])
    
    # --- Results ---
    
    # 1. Performance Overview
    col1, col2, col3 = st.columns(3)
    col1.metric("Strategy CAGR", f"{metrics.get('CAGR', 0):.2%}")
    col2.metric("Max Drawdown", f"{metrics.get('Max Drawdown', 0):.2%}")
    col3.metric("Sharpe Ratio", f"{metrics.get('Sharpe Ratio', 0):.2f}")

    # 2. Equity Curve Comparison
    st.subheader("Performance Comparison")
    
    if not df_strat.empty and 'Date' in df_strat.columns:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df_strat['Date'], y=df_strat['Value'], name="Adaptive Engine", line=dict(color='green', width=2)))
        fig.add_trace(go.Scatter(x=df_bench['Date'], y=df_bench['Value'], name="Benchmark (No Risk Engine)", line=dict(color='gray', dash='dash')))
        st.plotly_chart(fig, use_container_width=True)
        
        # 3. Regime & Allocation
        st.subheader("Regime Detection & Asset Allocation")
        
        fig_alloc = px.area(df_strat, x='Date', y=['Equity_Weight', 'Bonds_Weight', 'Cash_Weight'], 
                            title="Dynamic Asset Allocation Over Time",
                            color_discrete_map={'Equity_Weight': 'green', 'Bonds_Weight': 'blue', 'Cash_Weight': 'gray'})
        st.plotly_chart(fig_alloc, use_container_width=True)
    else:
        st.warning("No simulation data generated. Try selecting a longer date range (at least 1 year for warmup).")

    # --- INNOVATION SECTION: Transparent Brain (XAI) ---
    st.markdown("---")
    st.header("🧠 Transparent Brain (Explainable AI)")
    
    xai_data = data.get('xai_data')
    
    col_xai_1, col_xai_2 = st.columns([2, 1])
    
    with col_xai_1:
        st.subheader("Why did the AI choose this Regime?")
        if xai_data:
            try:
                # Reconstruct Plot locally using raw data
                feature_names = xai_data['feature_names']
                shap_values = xai_data['shap_values']
                prediction = xai_data['prediction']
                
                # Sort and Plot
                vals = np.array(shap_values)
                indices = np.argsort(np.abs(vals))
                
                # Filter valid indices
                valid_indices = [i for i in indices if i < len(feature_names)]
                
                fig_shap, ax = plt.subplots(figsize=(8, 4))
                colors = ['red' if x < 0 else 'green' for x in vals[valid_indices]]
                
                ax.barh(range(len(valid_indices)), vals[valid_indices], color=colors)
                ax.set_yticks(range(len(valid_indices)))
                ax.set_yticklabels([feature_names[i] for i in valid_indices])
                ax.set_xlabel(f"Contribution to '{prediction}' Regime")
                ax.set_title("Why did the AI choose this Regime? (SHAP Values)")
                plt.tight_layout()
                
                st.pyplot(fig_shap)
            except Exception as e:
                st.error(f"Error rendering XAI plot: {e}")
        else:
            st.info("No XAI data available (Need more than 1 data point).")
            
    with col_xai_2:
        st.info(f"**Current Regime:** {data['explanation']}")

    # --- INNOVATION SECTION: Crisis Lab ---
    st.markdown("---")
    st.header("🧪 Crisis Lab (Interactive Stress Test)")
    
    # Initialize Session State for Crisis (if not exists)
    if 'crisis_simulated' not in st.session_state:
        st.session_state.crisis_simulated = False
        st.session_state.crisis_result = None
    
    with st.expander("Running a Crisis Simulation...", expanded=True):
        shock_val = st.slider("Inject Immediate Market Shock (%)", -20.0, 5.0, -5.0)
        vol_spike = st.slider("Inject Volatility Spike (Multiplier)", 1.0, 5.0, 2.0)
        
        if st.button("Simulate Crisis Reaction"):
            # Check for valid data
            if df_strat.empty or 'Equity_Weight' not in df_strat.columns:
                st.error("Cannot run crisis simulation: No valid simulation data available.")
            else:
                # CURRENT Allocation
                curr_eq = df_strat['Equity_Weight'].iloc[-1]
                curr_cash = df_strat['Cash_Weight'].iloc[-1]
                
                # API Call
                try:
                    payload_crisis = {
                        "current_equity": curr_eq,
                        "current_cash": curr_cash,
                        "shock_percent": shock_val,
                        "volatility_spike": vol_spike
                    }
                    resp_crisis = requests.post(f"{API_URL}/crisis", json=payload_crisis)
                    
                    if resp_crisis.status_code == 200:
                        st.session_state.crisis_result = resp_crisis.json()
                        st.session_state.crisis_simulated = True
                    else:
                        st.error("Crisis API Failed.")
                except Exception as e:
                    st.error(f"Crisis Connection Error: {e}")
        
        # Display Results
        if st.session_state.crisis_simulated and st.session_state.crisis_result:
            res = st.session_state.crisis_result
            impact = res['impact_value']
            msg = res['message']
            new_eq = res['new_equity_weight']
            new_cash = res['new_cash_weight']
            
            st.write(f"**Immediate Impact:** Portfolio Value changes by {impact:.2%}")
            
            st.subheader("AI Engine Reaction:")
            if "Cutting Equity" in msg:
                st.error(msg)
                
                curr_eq_display = df_strat['Equity_Weight'].iloc[-1] * 100
                curr_cash_display = df_strat['Cash_Weight'].iloc[-1] * 100
                new_eq_display = new_eq * 100
                new_cash_display = new_cash * 100
                
                col_c1, col_c2 = st.columns(2)
                col_c1.metric("Projected Equity Allocation", f"{new_eq_display:.1f}%", f"{new_eq_display - curr_eq_display:.1f}%")
                col_c2.metric("Projected Cash Allocation", f"{new_cash_display:.1f}%", f"{new_cash_display - curr_cash_display:.1f}%")
            else:
                st.success(msg)

else:
    st.info("In the sidebar, select a ticker and date range, then click 'Run Simulation'.")

