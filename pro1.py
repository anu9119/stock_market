"""
stock_market_eda.py
Single-file EDA project for stock-market dataset (AAPL, MSFT, NFLX, GOOG)
Follows the example and steps described in the provided PDF. :contentReference[oaicite:1]{index=1}

Usage:
    python stock_market_eda.py
Outputs:
    - PNG plots saved in ./outputs/
    - Optional profiling report saved in ./outputs/profile_report.html (if ydata_profiling installed)
Notes:
    - Expects a CSV named 'stocks.csv' in the working directory (same format as PDF).
    - If not found, tries to download from the Google Drive link embedded in the PDF using gdown.
    - If gdown unavailable or download fails, falls back to yfinance to fetch last 3 months for tickers:
      AAPL, MSFT, NFLX, GOOG.
"""

import os
import sys
import warnings
from datetime import datetime, timedelta

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# --- Optional packages used if available ---
try:
    import yfinance as yf
except Exception:
    yf = None

try:
    import gdown
except Exception:
    gdown = None

# Try to import ydata_profiling (replacement for pandas_profiling)
try:
    from ydata_profiling import ProfileReport
    profiling_available = True
except Exception:
    profiling_available = False

# -------------------------
# Configuration
# -------------------------
DATA_LOCAL = "stocks.csv"            # local filename to look for
OUTPUT_DIR = "outputs"               # directory to save plots/reports
GDRIVE_FILE_ID = "1i7Too9BOI6-A2QdfPsqGi2CzID09fVLE"  # from PDF link (Drive file id)
GDRIVE_URL = f"https://drive.google.com/uc?id={GDRIVE_FILE_ID}&export=download"
TICKERS_FALLBACK = ["AAPL", "MSFT", "NFLX", "GOOG"]
PLOT_DPI = 120

os.makedirs(OUTPUT_DIR, exist_ok=True)

# -------------------------
# Utility functions
# -------------------------
def attempt_load_local(path=DATA_LOCAL):
    if os.path.exists(path):
        print(f"[INFO] Loading local dataset '{path}'")
        return pd.read_csv(path)
    return None

def attempt_download_gdrive(url=GDRIVE_URL, dest=DATA_LOCAL):
    if gdown is None:
        print("[WARN] gdown not installed; skipping gdrive download attempt.")
        return None
    try:
        print("[INFO] Attempting to download dataset from Google Drive...")
        gdown.download(url, dest, quiet=False)
        if os.path.exists(dest):
            print(f"[INFO] Downloaded dataset to '{dest}'")
            return pd.read_csv(dest)
    except Exception as e:
        print(f"[ERROR] Google Drive download failed: {e}")
    return None

def attempt_yfinance_fetch(tickers=TICKERS_FALLBACK, period_days=120):
    if yf is None:
        print("[WARN] yfinance not installed; cannot fetch remote data.")
        return None
    try:
        end = datetime.today()
        start = end - timedelta(days=period_days)
        print(f"[INFO] Fetching data from yfinance for {tickers} from {start.date()} to {end.date()}")
        all_df = []
        for t in tickers:
            df = yf.download(t, start=start.strftime("%Y-%m-%d"), end=end.strftime("%Y-%m-%d"), progress=False)
            if df.empty:
                print(f"[WARN] No data for {t}")
                continue
            df = df.reset_index()
            df["Ticker"] = t
            # adapt column names to match expected schema (Open, High, Low, Close, Adj Close, Volume)
            df.rename(columns={"Adj Close": "Adj Close"}, inplace=True)
            all_df.append(df[["Ticker", "Date", "Open", "High", "Low", "Close", "Adj Close", "Volume"]])
        if not all_df:
            return None
        result = pd.concat(all_df, ignore_index=True)
        print("[INFO] yfinance fetch completed.")
        return result
    except Exception as e:
        print(f"[ERROR] yfinance fetch failed: {e}")
        return None

def load_dataset():
    # 1) try local
    df = attempt_load_local(DATA_LOCAL)
    if df is not None:
        return df
    # 2) try gdrive
    df = attempt_download_gdrive()
    if df is not None:
        return df
    # 3) fallback to yfinance
    df = attempt_yfinance_fetch()
    if df is not None:
        return df
    raise FileNotFoundError("Dataset not found locally and remote download failed. "
                            "Place 'stocks.csv' in the working dir or install gdown/yfinance.")

def sanitize_and_inspect(df):
    print("\n[INFO] Initial dataframe shape:", df.shape)
    # unify column names (strip spaces)
    df.columns = [c.strip() for c in df.columns]
    # ensure Date column exists and is datetime
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"])
    else:
        raise KeyError("Expected a 'Date' column in the dataset.")
    # ensure Ticker column exists
    if "Ticker" not in df.columns:
        # attempt to infer ticker column if single ticker file
        print("[WARN] 'Ticker' column not found. If this is single-ticker data, adding a default ticker 'UNKNOWN'.")
        df["Ticker"] = "UNKNOWN"
    # check numeric columns
    for col in ["Open", "High", "Low", "Close", "Adj Close", "Volume"]:
        if col not in df.columns:
            raise KeyError(f"Expected column '{col}' in dataset.")
    # sort by date
    df = df.sort_values(["Ticker", "Date"]).reset_index(drop=True)
    print("[INFO] After sanitization shape:", df.shape)
    print("\n[INFO] Data types:\n", df.dtypes)
    print("\n[INFO] Nulls per column:\n", df.isnull().sum())
    return df

# -------------------------
# EDA functions
# -------------------------
def basic_summary(df):
    print("\n--- BASIC SUMMARY ---")
    print(df.describe(include='all'))
    print("\nUnique tickers:", df['Ticker'].unique())
    print("Date range:", df['Date'].min(), "to", df['Date'].max())

def plot_closing_price_timeseries(df, outdir=OUTPUT_DIR):
    plt.figure(figsize=(12, 6), dpi=PLOT_DPI)
    sns.lineplot(data=df, x="Date", y="Close", hue="Ticker")
    plt.title("Closing Price Time Series by Ticker")
    plt.tight_layout()
    out = os.path.join(outdir, "closing_price_timeseries.png")
    plt.savefig(out)
    plt.close()
    print(f"[SAVED] {out}")

def plot_moving_averages(df, outdir=OUTPUT_DIR, windows=(7, 21, 50)):
    for ticker, grp in df.groupby("Ticker"):
        g = grp.set_index("Date").sort_index()
        plt.figure(figsize=(12, 6), dpi=PLOT_DPI)
        plt.plot(g.index, g["Close"], label="Close")
        for w in windows:
            ma = g["Close"].rolling(window=w).mean()
            plt.plot(g.index, ma, label=f"MA{w}")
        plt.title(f"{ticker} - Close Price & Moving Averages")
        plt.legend()
        plt.tight_layout()
        out = os.path.join(outdir, f"{ticker}_moving_averages.png")
        plt.savefig(out)
        plt.close()
        print(f"[SAVED] {out}")

def compute_volatility(df, window=21):
    # volatility per ticker: rolling standard deviation of daily returns
    out = []
    for ticker, grp in df.groupby("Ticker"):
        g = grp.sort_values("Date").copy()
        g["Return"] = g["Close"].pct_change()
        g["Volatility"] = g["Return"].rolling(window=window).std() * np.sqrt(252)  # annualized
        out.append(g)
    res = pd.concat(out, ignore_index=True)
    return res

def plot_volatility(df_with_vol, outdir=OUTPUT_DIR):
    plt.figure(figsize=(12,6), dpi=PLOT_DPI)
    sns.lineplot(data=df_with_vol, x="Date", y="Volatility", hue="Ticker")
    plt.title("Annualized Volatility (rolling window)")
    plt.tight_layout()
    out = os.path.join(outdir, "volatility_timeseries.png")
    plt.savefig(out)
    plt.close()
    print(f"[SAVED] {out}")

def plot_volume_bar(df, outdir=OUTPUT_DIR):
    vol_sum = df.groupby("Ticker")["Volume"].sum().sort_values(ascending=False)
    plt.figure(figsize=(8,6), dpi=PLOT_DPI)
    sns.barplot(x=vol_sum.index, y=vol_sum.values)
    plt.title("Total Volume by Ticker")
    plt.ylabel("Total Volume")
    plt.tight_layout()
    out = os.path.join(outdir, "total_volume_by_ticker.png")
    plt.savefig(out)
    plt.close()
    print(f"[SAVED] {out}")

def plot_boxplot_close(df, outdir=OUTPUT_DIR):
    plt.figure(figsize=(8,6), dpi=PLOT_DPI)
    sns.boxplot(x="Ticker", y="Close", data=df)
    plt.title("Close Price Distribution by Ticker")
    plt.tight_layout()
    out = os.path.join(outdir, "boxplot_close_by_ticker.png")
    plt.savefig(out)
    plt.close()
    print(f"[SAVED] {out}")

def scatter_volume_vs_close(df, outdir=OUTPUT_DIR):
    plt.figure(figsize=(8,6), dpi=PLOT_DPI)
    sns.scatterplot(x="Volume", y="Close", hue="Ticker", data=df, alpha=0.6)
    plt.title("Volume vs Close Price")
    plt.tight_layout()
    out = os.path.join(outdir, "volume_vs_close_scatter.png")
    plt.savefig(out)
    plt.close()
    print(f"[SAVED] {out}")

def correlation_analysis(df, outdir=OUTPUT_DIR):
    # pivot close prices by date
    pivot = df.pivot_table(values="Close", index="Date", columns="Ticker")
    corr = pivot.corr()
    plt.figure(figsize=(8,6), dpi=PLOT_DPI)
    sns.heatmap(corr, annot=True, cmap="coolwarm", vmin=-1, vmax=1)
    plt.title("Correlation Matrix between Tickers (Close Prices)")
    plt.tight_layout()
    out = os.path.join(outdir, "correlation_heatmap.png")
    plt.savefig(out)
    plt.close()
    print(f"[SAVED] {out}")
    return corr

def rolling_correlation(df, ticker_x, ticker_y, window=21, outdir=OUTPUT_DIR):
    pivot = df.pivot_table(values="Close", index="Date", columns="Ticker")
    if ticker_x not in pivot.columns or ticker_y not in pivot.columns:
        print(f"[WARN] One of {ticker_x},{ticker_y} not present for rolling correlation.")
        return
    roll_corr = pivot[ticker_x].rolling(window).corr(pivot[ticker_y])
    plt.figure(figsize=(12,6), dpi=PLOT_DPI)
    plt.plot(roll_corr.index, roll_corr.values)
    plt.title(f"Rolling Correlation ({window} days) between {ticker_x} and {ticker_y}")
    plt.tight_layout()
    out = os.path.join(outdir, f"rolling_corr_{ticker_x}_{ticker_y}.png")
    plt.savefig(out)
    plt.close()
    print(f"[SAVED] {out}")

# -------------------------
# Main workflow
# -------------------------
def main():
    try:
        df = load_dataset()
    except Exception as e:
        print("[FATAL] Could not load dataset:", e)
        sys.exit(1)

    # sanitize and inspect
    df = sanitize_and_inspect(df)

    # Basic summary
    basic_summary(df)

    # Visualizations & EDA
    print("\n[INFO] Generating visualizations...")
    plot_closing_price_timeseries(df)
    plot_moving_averages(df)
    plot_volume_bar(df)
    plot_boxplot_close(df)
    scatter_volume_vs_close(df)

    # Volatility
    df_vol = compute_volatility(df, window=21)
    plot_volatility(df_vol)

    # Correlation
    corr = correlation_analysis(df)
    print("\n[INFO] Correlation matrix:\n", corr)

    # Rolling correlation for first two tickers (if available)
    tickers = list(df['Ticker'].unique())
    if len(tickers) >= 2:
        rolling_correlation(df, tickers[0], tickers[1], window=21)

    # Save a small summary CSV
    summary = df.groupby("Ticker").agg(
        start_date=("Date", "min"),
        end_date=("Date", "max"),
        mean_close=("Close", "mean"),
        median_close=("Close", "median"),
        std_close=("Close", "std"),
        total_volume=("Volume", "sum"),
    ).reset_index()
    summary_csv = os.path.join(OUTPUT_DIR, "summary_by_ticker.csv")
    summary.to_csv(summary_csv, index=False)
    print(f"[SAVED] {summary_csv}")

    # Optional: profiling report (if installed)
    if profiling_available:
        print("[INFO] Generating profiling report (ydata_profiling)...")
        try:
            profile = ProfileReport(df, title="Stock Market Analysis Profile", explorative=True)
            profile_out = os.path.join(OUTPUT_DIR, "profile_report.html")
            profile.to_file(profile_out)
            print(f"[SAVED] Profile report at {profile_out}")
        except Exception as e:
            print("[WARN] Profiling failed:", e)
    else:
        print("[INFO] ydata_profiling not installed; skipping profile report. "
              "Install with 'pip install ydata-profiling' to enable.")

    print("\n[COMPLETE] EDA complete. Check the ./outputs/ folder for plots and summary files.")

if __name__ == "__main__":
    main()
