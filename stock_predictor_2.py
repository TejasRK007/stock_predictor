import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from pykalman import KalmanFilter
import joblib

# ==============================================================================
# --- Step 1: Load and Preprocess Data ---
# ==============================================================================
def load_custom_stock_data(csv_path):
    """
    Loads and preprocesses stock data from a CSV file.
    
    Args:
        csv_path (str): The path to the CSV file.
    
    Returns:
        pd.DataFrame: The preprocessed stock data.
    """
    df_raw = pd.read_csv(csv_path, skiprows=2)
    df_raw.columns = ['Date', 'Close', 'High', 'Low', 'Open', 'Volume']
    df_raw['Date'] = pd.to_datetime(df_raw['Date'], errors='coerce')
    df_raw.dropna(subset=['Date'], inplace=True)
    # Fix: Changed 'df' to 'df_raw' to resolve the NameError
    df_raw['Volume'] = pd.to_numeric(df_raw['Volume'], errors='coerce').astype(int)
    numeric_cols = ['Close', 'High', 'Low', 'Open']
    df_raw[numeric_cols] = df_raw[numeric_cols].astype(float)
    df_raw = df_raw.sort_values('Date')
    return df_raw

# ==============================================================================
# --- Step 2: Feature Engineering ---
# ==============================================================================
def add_technical_features(df):
    """
    Calculates and adds simple technical indicators.
    
    Args:
        df (pd.DataFrame): The input dataframe.
    
    Returns:
        pd.DataFrame: The dataframe with new features.
    """
    # Simple Moving Averages (will be used for initial ranking but not final model)
    df['MA5'] = df['Close'].rolling(window=5).mean()
    df['MA10'] = df['Close'].rolling(window=10).mean()
    
    # Momentum and Volatility
    df['Momentum'] = df['Close'] - df['Close'].shift(5)
    df['Volatility'] = df['Close'].rolling(window=5).std()

    # --- New Features ---
    # Lagged features (previous day's prices)
    df['Close_lag1'] = df['Close'].shift(1)
    df['Close_lag2'] = df['Close'].shift(2)
    
    # Price and Volume Change Percentage
    # Corrected to prevent division by zero, which causes 'inf' values
    df['Price_Change_pct'] = np.where(
        df['Open'] != 0, 
        (df['Close'] - df['Open']) / df['Open'], 
        0
    )
    df['Volume_Change_pct'] = np.where(
        df['Volume'].shift(1) != 0, 
        (df['Volume'] - df['Volume'].shift(1)) / df['Volume'].shift(1), 
        0
    )
    
    # --- Smoothing Filters ---
    # Exponential Smoothing
    try:
        # Use a short smoothing period for the initial run
        model = ExponentialSmoothing(df['Close'], trend='add', seasonal=None, seasonal_periods=50)
        fit = model.fit()
        df['Exponential_Smooth_Close'] = fit.fittedvalues
    except Exception as e:
        print(f"Error applying Exponential Smoothing: {e}. Skipping this feature.")
        df['Exponential_Smooth_Close'] = df['Close'] # Fallback to original close price

    # Kalman Filter
    try:
        kf = KalmanFilter(initial_state_mean=df['Close'].iloc[0], n_dim_obs=1)
        (smoothed_state_means, _) = kf.filter(df['Close'].values)
        df['Kalman_Filter_Close'] = smoothed_state_means.flatten()
    except Exception as e:
        print(f"Error applying Kalman Filter: {e}. Skipping this feature.")
        df['Kalman_Filter_Close'] = df['Close'] # Fallback to original close price
    
    df.dropna(inplace=True)
    return df

# ==============================================================================
# --- Step 3: Prepare Features and Target ---
# ==============================================================================
def prepare_model_data(df):
    """
    Creates the target variable and defines features.
    
    Args:
        df (pd.DataFrame): The dataframe with features.
    
    Returns:
        tuple: A tuple containing features (X) and target (y).
    """
    # Use a smoothed future average as the target
    df['Target'] = df['Close'].shift(-1).rolling(window=2).mean()
    df.dropna(inplace=True)
    
    # All features for the initial ranking
    features = ['Open', 'High', 'Low', 'Close', 'Volume', 'MA5', 'MA10', 
                'Momentum', 'Volatility', 'Close_lag1', 'Close_lag2', 
                'Price_Change_pct', 'Volume_Change_pct', 
                'Exponential_Smooth_Close', 'Kalman_Filter_Close']
    
    X = df[features]
    y = df['Target']
    return X, y

# ==============================================================================
# --- Step 4: Train, Select Features, Retrain, and Predict ---
# ==============================================================================
def train_and_predict_rf(X, y):
    """
    Trains a RandomForestRegressor model, selects the top N features,
    retrains with the reduced feature set, and makes a prediction.
    
    Args:
        X (pd.DataFrame): All potential features.
        y (pd.Series): Target.
    
    Returns:
        float: The predicted next day's close price.
    """
    # Split data into training and test sets for evaluation
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # --- Feature Selection using RandomForest Feature Importance ---
    print("\n--- Step 4a: Selecting top features ---")
    
    # Train an initial model on all features to get importances
    initial_model = RandomForestRegressor(
        n_estimators=200, 
        max_depth=8,  # Updated hyperparameter
        min_samples_leaf=4, # Updated hyperparameter
        random_state=42
    )
    initial_model.fit(X_train, y_train)

    # Get feature importances
    importances = initial_model.feature_importances_
    feature_names = X_train.columns
    feature_importance_df = pd.DataFrame({'feature': feature_names, 'importance': importances})
    feature_importance_df = feature_importance_df.sort_values(by='importance', ascending=False)
    
    # Select the top 5 features
    top_n_features = feature_importance_df['feature'].head(5).tolist()
    print(f"⭐ Top 5 most important features selected: {top_n_features}")

    # Create new feature and target datasets with only the top N features
    X_train_top_n = X_train[top_n_features]
    X_test_top_n = X_test[top_n_features]

    # --- Retrain the model using only the top N features ---
    print("\n--- Step 4b: Retraining model with top 5 features ---")
    final_model = RandomForestRegressor(
        n_estimators=200,
        max_depth=8,  # Updated hyperparameter
        min_samples_leaf=4, # Updated hyperparameter
        random_state=42
    )
    final_model.fit(X_train_top_n, y_train)

    y_pred = final_model.predict(X_test_top_n)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    print(f"✅ Final Random Forest Model trained. RMSE on test set: {rmse:.2f}")

    # --- Model Persistence ---
    joblib.dump(final_model, 'trained_model.pkl')
    print("💾 Trained model saved to 'trained_model.pkl'")

    # --- Final Prediction ---
    latest_input = X.iloc[[-1]][top_n_features]
    next_day_prediction = final_model.predict(latest_input)[0]
    print(f"📈 Predicted next day's close: {next_day_prediction:.2f}")
    return next_day_prediction

# ==============================================================================
# --- Pipeline Execution ---
# ==============================================================================
if __name__ == "__main__":
    try:
        # Load and preprocess data
        print("Loading and preprocessing data...")
        data = load_custom_stock_data('ULTRACEMCO.NS_data.csv')
        
        # Add technical features
        print("Adding technical features...")
        data = add_technical_features(data)
        
        # Print sample of the data
        print("\n--- Sample Data ---")
        print(data.tail())
        
        # Prepare features and target
        print("\nPreparing data for model...")
        X, y = prepare_model_data(data)
        
        # Train model and predict
        print("\nTraining model and predicting...")
        predicted_close = train_and_predict_rf(X, y)

    except FileNotFoundError:
        print("❌ Error: The file 'TATASTEEL.NS_data.csv' was not found.")
        print("Please ensure the CSV file is in the same directory as the script.")
    except Exception as e:
        print(f"❌ An unexpected error occurred: {e}")
