# quant_strategy_selector.py
# STREAMLIT APP: Quant Strategy Selector 🚀
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize

st.set_page_config(page_title="Quant Strategy Selector", layout="wide")
plt.style.use("seaborn-v0_8")


# STRATEGY FUNCTIONS
def sma_strategy(prices, fast=50, slow=200):
    sma_fast = prices.rolling(fast).mean()
    sma_slow = prices.rolling(slow).mean()
    return np.where(sma_fast > sma_slow, 1, -1)

def ema_strategy(prices, fast=12, slow=26):
    ema_fast = prices.ewm(span=fast, adjust=False).mean()
    ema_slow = prices.ewm(span=slow, adjust=False).mean()
    return np.where(ema_fast > ema_slow, 1, -1)

def rsi_strategy(prices, period=14, lower=30, upper=70):
    delta = prices.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(period).mean()
    avg_loss = loss.rolling(period).mean()
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    return np.where(rsi < lower, 1, np.where(rsi > upper, -1, 0))

def bollinger_strategy(prices, window=20, num_std=2):
    ma = prices.rolling(window).mean()
    std = prices.rolling(window).std()
    upper = ma + num_std * std
    lower = ma - num_std * std
    return np.where(prices < lower, 1, np.where(prices > upper, -1, 0))

def macd_strategy(prices, fast=12, slow=26, signal=9):
    ema_fast = prices.ewm(span=fast, adjust=False).mean()
    ema_slow = prices.ewm(span=slow, adjust=False).mean()
    macd = ema_fast - ema_slow
    signal_line = macd.ewm(span=signal, adjust=False).mean()
    return np.where(macd > signal_line, 1, -1)

# Strategy mapping
strategy_functions = {
    "SMA": sma_strategy,
    "EMA": ema_strategy,
    "RSI": rsi_strategy,
    "Bollinger Bands": bollinger_strategy,
    "MACD": macd_strategy,
}

# HELPER FUNCTIONS

def sharpe_ratio(returns):
    mean_ret = returns.mean() * 252
    std_ret = returns.std() * np.sqrt(252)
    return mean_ret / std_ret if std_ret != 0 else 0

def run_strategy(data, func):
    signal = pd.DataFrame(func(data), index=data.index, columns=data.columns)
    returns = data.pct_change().dropna()
    strat_ret = (signal.shift(1) * returns).mean(axis=1)
    return strat_ret

def optimize_combo(strategies):
    def neg_sharpe(weights):
        combined = sum(w * strat for w, strat in zip(weights, strategies))
        return -sharpe_ratio(combined)
    n = len(strategies)
    cons = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1})
    bounds = tuple((0, 1) for _ in range(n))
    res = minimize(neg_sharpe, [1/n]*n, bounds=bounds, constraints=cons)
    return res.x, -res.fun


# STREAMLIT INTERFACE

st.title("🚀 Quant Strategy Selector")
st.write("Select your portfolio and strategies to find the most effective trading system by Sharpe Ratio.")

# Sidebar for selections
with st.sidebar:
    st.header("📊 Input Parameters")

    tickers = st.multiselect(
        "Select Stocks (1 to 10):",
        ['AAPL','MSFT','NVDA','META','AMZN','TSLA','JPM','XOM','GOOG','NFLX','F','INTC'],
        default=['AAPL','MSFT']
    )

    selected_strats = st.multiselect(
        "Select Strategies to Test:",
        list(strategy_functions.keys()),
        default=['SMA','RSI']
    )

    start_date = st.date_input("Start Date", pd.to_datetime("2020-01-01"))
    end_date = st.date_input("End Date", pd.to_datetime("2024-12-31"))

    run_btn = st.button("Run Backtest")


# MAIN EXECUTION

if run_btn:
    if not tickers or not selected_strats:
        st.error("⚠️ Please select at least one stock and one strategy.")
    else:
        st.info("Fetching price data...")
        prices = yf.download(tickers, start=start_date, end=end_date, auto_adjust=False)['Adj Close']

        results = {}
        sharpe_values = {}

        # Run each selected strategy
        for strat in selected_strats:
            func = strategy_functions[strat]
            strat_ret = run_strategy(prices, func)
            sharpe = sharpe_ratio(strat_ret)
            results[strat] = strat_ret
            sharpe_values[strat] = sharpe

        # Combine strategies
        weights, combo_sharpe = optimize_combo(list(results.values()))
        combo_ret = sum(w * results[s] for w, s in zip(weights, selected_strats))

        # Calculate cumulative returns
        cum_returns = {s: (1 + r).cumprod() for s, r in results.items()}
        cum_returns["Combined"] = (1 + combo_ret).cumprod()

        # -------------------------------------------------------------------
        # PLOTS
        # -------------------------------------------------------------------
        st.subheader("📈 Cumulative Returns Comparison")
        fig, ax = plt.subplots(figsize=(12,6))
        for s, cum in cum_returns.items():
            ax.plot(cum, label=f"{s} (Sharpe={sharpe_values.get(s, combo_sharpe):.2f})")
        ax.set_title("Cumulative Returns Across Strategies")
        ax.set_xlabel("Date")
        ax.set_ylabel("Growth of $1")
        ax.legend()
        ax.grid(True, linestyle='--', alpha=0.7)
        st.pyplot(fig)

        # Risk vs Return Plot
        ann_rets = [r.mean()*252 for r in list(results.values()) + [combo_ret]]
        ann_vols = [r.std()*np.sqrt(252) for r in list(results.values()) + [combo_ret]]
        labels = list(selected_strats) + ["Combined"]

        st.subheader("⚖️ Risk vs Return")
        fig2, ax2 = plt.subplots(figsize=(8,6))
        for i, lbl in enumerate(labels):
            ax2.scatter(ann_vols[i], ann_rets[i], s=100, label=f"{lbl}")
        ax2.set_xlabel("Annualized Volatility")
        ax2.set_ylabel("Annualized Return")
        ax2.legend()
        ax2.grid(True, linestyle='--', alpha=0.7)
        st.pyplot(fig2)

        
        # TEXT SUMMARY
        
        best_strat = max(sharpe_values, key=sharpe_values.get)
        best_single = sharpe_values[best_strat]
        st.subheader("🧠 Performance Summary")
        st.write(f"✅ **Best Single Strategy:** {best_strat} (Sharpe {best_single:.2f})")
        st.write(f"✅ **Best Combined Sharpe:** {combo_sharpe:.2f}")

        best_combo_strats = [s for w, s in zip(weights, selected_strats) if w > 0.05]
        combo_weights = [round(w,2) for w in weights]

        st.markdown(f"""
        **Selected Portfolio:** {', '.join(tickers)}  
        **Tested Strategies:** {', '.join(selected_strats)}  

        The optimizer found that combining **{', '.join(best_combo_strats)}** with weights  
        `{combo_weights}` gives the **highest Sharpe ratio ({combo_sharpe:.2f})**.

        💡 Interpretation:  
        For your chosen portfolio, this mix achieves a better balance of return and volatility  
        than any single strategy alone. Trend-following methods like SMA or MACD tend to work  
        better in trending stocks (e.g., tech), while RSI or Bollinger work better in range-bound assets.  
        """)

        st.success("✅ Backtest Complete! Explore plots and results above.")
