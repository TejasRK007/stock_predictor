import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

def load_custom_csv(file_path):
    # Skip metadata rows and load raw data
    raw_df = pd.read_csv(file_path, skiprows=3, header=None)

    # Rename columns manually
    raw_df.columns = ['Date', 'Close', 'High', 'Low', 'Open', 'Volume']

    # Clean and format data
    raw_df['Date'] = pd.to_datetime(raw_df['Date'], errors='coerce')
    raw_df['Volume'] = pd.to_numeric(raw_df['Volume'], errors='coerce')
    raw_df.dropna(inplace=True)
    raw_df = raw_df.sort_values('Date')

    return raw_df[['Open', 'High', 'Low', 'Close', 'Volume']]

def train_and_predict_close(df):
    # Feature Engineering
    df['MA5'] = df['Close'].rolling(window=5).mean()
    df['MA10'] = df['Close'].rolling(window=10).mean()
    df['Momentum'] = df['Close'] - df['Close'].shift(5)

    # Target variable: next day's Close
    df['Target'] = df['Close'].shift(-1)

    # Drop rows with NaN from rolling or shift
    df.dropna(inplace=True)

    # Feature matrix and target vector
    X = df[['Open', 'High', 'Low', 'Close', 'Volume', 'MA5', 'MA10', 'Momentum']]
    y = df['Target']

    # Train/Test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    # Train model
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Predict on most recent input
    latest_input = X.iloc[-1:].values
    predicted_close = model.predict(latest_input)[0]

    return round(predicted_close, 2)

# === Run the pipeline ===

if __name__ == "__main__":
    file_path = "AAPL_data.csv"  # Ensure file is in the correct path
    df = load_custom_csv(file_path)
    predicted_close = train_and_predict_close(df)
    print(f"Predicted next day close: {predicted_close}")