import requests
import json
import httpx # using httpx for async/sync client usually better but requests is fine for simple script
import time
import subprocess
import sys
import os
import signal

# Configuration
API_URL = "http://127.0.0.1:8000"

def test_root():
    print("Testing / ...")
    try:
        r = requests.get(f"{API_URL}/")
        assert r.status_code == 200
        print("✅ / Passed")
    except Exception as e:
        print(f"❌ / Failed: {e}")

def test_detect_regime():
    print("Testing /detect_regime ...")
    payload = {"volatility": 0.30, "trend_up": False}
    try:
        r = requests.post(f"{API_URL}/detect_regime", json=payload)
        assert r.status_code == 200
        data = r.json()
        assert "regime" in data
        # With vol 0.30 (default high vol is 0.20), should be High Volatility or Crash
        print(f"✅ /detect_regime Passed: {data}")
    except Exception as e:
        print(f"❌ /detect_regime Failed: {e}")

def test_allocate():
    print("Testing /allocate ...")
    payload = {"regime": "Bullish"}
    try:
        r = requests.post(f"{API_URL}/allocate", json=payload)
        assert r.status_code == 200
        data = r.json()
        assert data['Equity'] > 0.5 # Bullish should have high equity
        print(f"✅ /allocate Passed: {data}")
    except Exception as e:
        print(f"❌ /allocate Failed: {e}")

def test_risk_check():
    print("Testing /risk_check ...")
    payload = {
        "current_vol": 0.25, # High vol
        "current_drawdown": 0.05,
        "allocation": {"Equity": 0.7, "Bonds": 0.2, "Cash": 0.1}
    }
    try:
        r = requests.post(f"{API_URL}/risk_check", json=payload)
        assert r.status_code == 200
        data = r.json()
        assert data['modifier'] < 1.0 # Should reduce risk due to high vol
        print(f"✅ /risk_check Passed: {data}")
    except Exception as e:
        print(f"❌ /risk_check Failed: {e}")

def test_crisis():
    print("Testing /crisis ...")
    payload = {
        "current_equity": 0.6,
        "current_cash": 0.1,
        "shock_percent": -10.0,
        "volatility_spike": 2.5
    }
    try:
        r = requests.post(f"{API_URL}/crisis", json=payload)
        assert r.status_code == 200
        data = r.json()
        assert "message" in data
        assert "impact_value" in data
        print(f"✅ /crisis Passed: {data}")
    except Exception as e:
        print(f"❌ /crisis Failed: {e}")

def test_backtest():
    print("Testing /backtest ...")
    # Small date range for speed
    payload = {
        "ticker": "SPY",
        "start_date": "2023-01-01",
        "end_date": "2023-02-01" 
    }
    try:
        r = requests.post(f"{API_URL}/backtest", json=payload)
        if r.status_code != 200:
             print(f"Failed with {r.status_code}: {r.text}")
        assert r.status_code == 200
        data = r.json()
        assert "metrics_strategy" in data
        assert "xai_data" in data
        print(f"✅ /backtest Passed")
    except Exception as e:
        print(f"❌ /backtest Failed: {e}")

if __name__ == "__main__":
    # We assume the user creates a separate terminal for the API
    # But for automation, we can try to start it here or check if running
    
    # Simple check
    try:
        test_root()
        test_detect_regime()
        test_allocate()
        test_risk_check()
        test_crisis()
        test_backtest()
    except requests.exceptions.ConnectionError:
        print("⚠️ API not running. Please start endpoints first: uvicorn app.api.main:app --reload")
