import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

# --- Step 1: Load and Preprocess Data ---
def load_custom_stock_data(csv_path):
    """
    Loads and preprocesses stock data from a CSV file.
    """
    df_raw = pd.read_csv(csv_path, skiprows=2)
    df_raw.columns = ['Date', 'Close', 'High', 'Low', 'Open', 'Volume']
    df_raw['Date'] = pd.to_datetime(df_raw['Date'], errors='coerce')
    df_raw.dropna(subset=['Date'], inplace=True)
    df_raw['Volume'] = pd.to_numeric(df_raw['Volume'], errors='coerce').astype(int)
    numeric_cols = ['Close', 'High', 'Low', 'Open']
    df_raw[numeric_cols] = df_raw[numeric_cols].astype(float)
    df_raw = df_raw.sort_values('Date')
    return df_raw

# --- Step 2: Add Technical Features ---
def add_technical_features(df):
    """
    Calculates and adds several technical indicators as new columns to the dataframe.
    """
    df['MA5'] = df['Close'].rolling(window=5).mean()
    df['MA10'] = df['Close'].rolling(window=10).mean()
    df['Momentum'] = df['Close'] - df['Close'].shift(5)
    df['Volatility'] = df['Close'].rolling(window=5).std()
    
    df.dropna(inplace=True)
    
    return df

# --- Step 3: Prepare Data for Training ---
def prepare_model_data(df):
    """
    Adds a target column (next day's Close) and splits into features (X) and target (y).
    """
    df['Target'] = df['Close'].shift(-1)
    df.dropna(inplace=True)
    
    features = ['Open', 'High', 'Low', 'Close', 'Volume', 'MA5', 'MA10', 'Momentum', 'Volatility']
    X = df[features]
    y = df['Target']
    
    return X, y

# --- Step 4: Train and Predict (with Rolling Window) ---
def train_and_predict(X, y):
    """
    Trains a RandomForestRegressor on a recent rolling window of data
    and predicts the next day's Close.
    """
    # Use the last 5 years of data for a more relevant training set
    training_window_size = 5 * 252  # Approximately 5 years of trading days
    if len(X) < training_window_size:
        print("Warning: Dataset is too small for a 5-year rolling window. Using entire dataset.")
        training_window_size = len(X) // 2

    # Split the data into a training window and a test set
    X_train = X.iloc[-training_window_size:-int(training_window_size * 0.2)]
    y_train = y.iloc[-training_window_size:-int(training_window_size * 0.2)]
    X_test = X.iloc[-int(training_window_size * 0.2):]
    y_test = y.iloc[-int(training_window_size * 0.2):]
    
    # Initialize and train the model
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Evaluate model performance
    y_pred = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    print(f"\n✅ Model trained. RMSE on test set: {rmse:.2f}")
    
    # Predict the next day's close using the most recent row
    latest_input = X.iloc[[-1]]
    next_day_prediction = model.predict(latest_input)[0]
    print(f"📈 Predicted next day's close: {next_day_prediction:.2f}")
    return next_day_prediction

# --- Execution ---

# 1. Load the stock data (e.g., using 20 years of data as planned)
data = load_custom_stock_data('AAPL_20yr_data.csv')

# 2. Add technical features to the loaded data
data = add_technical_features(data)

# 3. Display the processed dataframe to verify the results
print("--- DataFrame Head (First 5 rows) ---")
print(data.head())
print("\n--- DataFrame Tail (Last 5 rows) ---")
print(data.tail())

# 4. Prepare data for model training
X, y = prepare_model_data(data)

# 5. Train the model and get the final prediction
predicted_close = train_and_predict(X, y)