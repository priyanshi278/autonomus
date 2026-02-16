from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Optional, Any
from app.core.backtester import Backtester
from app.core.explainer import Explainer
from app.core.xai_engine import XAIEngine
from app.core.regime_detector import RegimeDetector
from app.core.allocation_engine import AllocationEngine
from app.core.risk_manager import RiskManager
import pandas as pd
import numpy as np

app = FastAPI(title="Autonomous Adaptive Portfolio Engine")

# --- Data Models ---
class BacktestRequest(BaseModel):
    ticker: str
    start_date: str
    end_date: str

class CrisisRequest(BaseModel):
    current_equity: float
    current_cash: float
    shock_percent: float
    volatility_spike: float

class RegimeRequest(BaseModel):
    volatility: float
    trend_up: bool # derived from (price > sma200)

class AllocationRequest(BaseModel):
    regime: str

class RiskRequest(BaseModel):
    current_vol: float
    current_drawdown: float
    allocation: Dict[str, float]

# --- Endpoints ---

@app.post("/backtest")
def run_backtest(request: BacktestRequest):
    try:
        # Run Strategy (With Risk Engine)
        backtester = Backtester(request.ticker, request.start_date, request.end_date)
        backtester.load_data()
        results = backtester.run(use_risk_engine=True)
        metrics = backtester.calculate_metrics(results)
        
        # Run Benchmark (Buy & Hold / Without Risk Engine)
        results_bench = backtester.run(use_risk_engine=False)
        metrics_bench = backtester.calculate_metrics(results_bench)
        
        # Generate Explanation (Text)
        explainer = Explainer()
        xai_data = None
        
        if not results.empty:
            last_row = results.iloc[-1]
            last_regime = last_row['Regime']
            last_alloc = {
                'Equity': last_row['Equity_Weight'],
                'Bonds': last_row['Bonds_Weight'],
                'Cash': last_row['Cash_Weight']
            }
            explanation = explainer.explain(last_regime, last_alloc, metrics)
            
            # Generate XAI Data (SHAP)
            if backtester.features is not None:
                xai = XAIEngine()
                # Reconstruct alignment for training
                feat_df = backtester.features.shift(1).dropna()
                common_dates = results.index.tolist()
                feat_df = feat_df[feat_df.index.isin(common_dates)]
                regimes_list = results.loc[results.index.isin(feat_df.index), 'Regime'].tolist()
                
                if len(feat_df) > 0:
                    xai.train_surrogate(feat_df, regimes_list)
                    last_date = results.index[-1]
                    if last_date in feat_df.index:
                        last_feat_row = feat_df.loc[[last_date]].iloc[0:1]
                        xai_data = xai.get_shap_data(last_feat_row)

        else:
            explanation = "No data available."
            xai_data = None

        # Helper to clean NaNs for JSON
        def clean_nan(obj):
            if isinstance(obj, float) and (obj != obj or obj == float('inf') or obj == float('-inf')):
                return None
            return obj

        return {
            "metrics_strategy": {k: clean_nan(v) for k, v in metrics.items()},
            "metrics_benchmark": {k: clean_nan(v) for k, v in metrics_bench.items()},
            "data_strategy": results.reset_index().to_dict(orient='records'),
            "data_benchmark": results_bench.reset_index().to_dict(orient='records'),
            "explanation": explanation,
            "xai_data": xai_data
        }
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/crisis")
def run_crisis_simulation(request: CrisisRequest):
    try:
        # Impact
        loss = request.current_equity * (request.shock_percent / 100.0)
        
        # Response Logic
        if request.volatility_spike > 1.5: 
            msg = "⚠️ HIGH VOLATILITY DETECTED! Cutting Equity Exposure."
            new_eq = 0.10 
            new_cash = 0.80 + (request.current_equity - 0.10) # assuming simple rebal
            # actually we just set target:
            new_cash = 0.90 # Simplified target logic matches dashboard
        else:
            msg = "Risk within limits. Holding positions."
            new_eq = request.current_equity
            new_cash = request.current_cash

        return {
            "impact_value": loss,
            "message": msg,
            "new_equity_weight": new_eq,
            "new_cash_weight": new_cash
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/detect_regime")
def detect_regime(request: RegimeRequest):
    try:
        # Reconstruct a dummy dataframe row for the detector
        # The detector checks 'Volatility' and 'Trend' (boolean check inside)
        # But wait, detector code:
        # volatility = last_row['Volatility']
        # trend_up = last_row['Trend'] == 1
        
        # So we can mock a row
        detector = RegimeDetector()
        
        # We need to bypass the strict DataFrame check or create one
        df = pd.DataFrame([{
            'Volatility': request.volatility,
            'Trend': 1 if request.trend_up else 0,
            'SMA_200': 100 # Dummy, not used if trend is passed as Trend column? 
            # Actually detector uses: if volatility > ... elif trend_up ...
            # it logic: trend_up = last_row['Trend'] == 1
        }])
        
        regime = detector.detect_regime(df)
        return {"regime": regime}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/allocate")
def allocate_capital(request: AllocationRequest):
    try:
        allocator = AllocationEngine()
        allocation = allocator.get_allocation(request.regime)
        return allocation
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/risk_check")
def check_risk(request: RiskRequest):
    try:
        rm = RiskManager()
        new_alloc, modifier = rm.apply_risk_controls(
            request.current_vol, 
            request.current_drawdown, 
            request.allocation
        )
        return {
            "allocation": new_alloc,
            "modifier": modifier
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
def read_root():
    return {"status": "System Operational"}
