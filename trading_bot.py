import pandas as pd
import pandas_ta as ta
from datetime import datetime

def analyze_stock_from_csv(stock_name: str, file_path: str, analysis_years: int) -> None:
    """
    Perform SMA crossover analysis on a given stock CSV file and print insights.
    """
    print(f"\n{'='*60}")
    print(f"Analyzing {stock_name}")
    print(f"{'='*60}\n")

    try:
        # Load data skipping metadata rows
        column_names = ['Date', 'Close', 'High', 'Low', 'Open', 'Volume']
        data = pd.read_csv(file_path, skiprows=3, names=column_names)
    except FileNotFoundError:
        print(f"❌ File not found: {file_path}")
        return
    except Exception as e:
        print(f"❌ Error loading data from '{file_path}': {e}")
        return

    # Parse and set Date index
    try:
        data['Date'] = pd.to_datetime(data['Date'], errors='coerce')
        data.dropna(subset=['Date'], inplace=True)
        data.set_index('Date', inplace=True)
    except Exception as e:
        print(f"❌ Failed to parse 'Date' column: {e}")
        return

    # Validate required column
    if 'Close' not in data.columns:
        print(f"❌ 'Close' column missing in {file_path}. Found columns: {data.columns.tolist()}")
        return

    # Time-filtering
    end_date = data.index.max()
    start_date = end_date - pd.DateOffset(years=analysis_years)
    filtered_data = data.loc[start_date:end_date].copy()

    if filtered_data.empty:
        print(f"⚠️ No data found in the last {analysis_years} years for {stock_name}.")
        return

    # Technical indicators
    filtered_data['SMA_50'] = ta.sma(filtered_data['Close'], length=50)
    filtered_data['SMA_200'] = ta.sma(filtered_data['Close'], length=200)
    filtered_data.dropna(inplace=True)

    if filtered_data.shape[0] < 2:
        print(f"⚠️ Not enough valid rows to perform analysis on {stock_name}.")
        return

    # Signal generation
    prev = filtered_data.iloc[-2]
    last = filtered_data.iloc[-1]

    if prev['SMA_50'] < prev['SMA_200'] and last['SMA_50'] > last['SMA_200']:
        signal = "BUY"
        comment = "Bullish Crossover (Golden Cross)"
    elif prev['SMA_50'] > prev['SMA_200'] and last['SMA_50'] < last['SMA_200']:
        signal = "SELL"
        comment = "Bearish Crossover (Death Cross)"
    else:
        signal = "HOLD"
        comment = "No crossover detected"

    # Result output
    print(f"Analysis Period  : {filtered_data.index.min().date()} ➝ {filtered_data.index.max().date()}")
    print(f"Last Close Price : ${last['Close']:.2f}")
    print(f"50-Day SMA       : ${last['SMA_50']:.2f}")
    print(f"200-Day SMA      : ${last['SMA_200']:.2f}")
    print(f"{'-'*60}")
    print(f"Signal           : {signal}")
    print(f"Interpretation   : {comment}")

if __name__ == "__main__":
    stock_data_sources = {
        'AAPL': 'AAPL_data.csv',
        'MSFT': 'MSFT_data.csv'
    }
    analysis_years = 3

    for stock, path in stock_data_sources.items():
        analyze_stock_from_csv(stock, path, analysis_years)