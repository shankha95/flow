import pandas as pd
import xgboost as xgb
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from typing import Tuple

# Paths configuration
#model_path = "/Users/shankhagupta/Desktop/Fed-xgb/clients/client1/models/round_1_client1.json"
model_path = "/Users/shankhagupta/Desktop/Fed-xgb/server/storage/global_models/global_round_1.json"
new_file_path = "/Users/shankhagupta/Desktop/FedL/merged_245_output.csv"
output_csv = "/Users/shankhagupta/Desktop/FedL/Xgboost/predicted_sum_avg_cpu.csv"

# Constants matching training configuration
INTERVAL_LENGTH = 300  # 5 minutes in seconds (matches data_utils.py)
ROLLING_WINDOW = 2     # Matches your DataPreprocessor setting

def load_and_preprocess_data(filepath: str) -> pd.DataFrame:
    """Load and preprocess raw data exactly like training pipeline"""
    data = pd.read_csv(filepath)
    
    # Convert timestamps (microseconds to seconds) - matches data_utils.py
    data['start_time'] = data['start_time'] / 1e6
    data['end_time'] = data['end_time'] / 1e6
    
    # Sort by time - matches data_utils.py
    return data.sort_values(by='start_time')

def create_time_intervals(data: pd.DataFrame) -> pd.DataFrame:
    """Create time interval aggregates matching data_utils.py exactly"""
    results = []
    current_start = data['start_time'].min()
    end_time = data['start_time'].max()

    while current_start < end_time:
        current_end = current_start + INTERVAL_LENGTH
        interval_data = data[
            (data['start_time'] >= current_start) & 
            (data['start_time'] < current_end)
        ]
        
        if not interval_data.empty:
            results.append({
                'unique_collection_ids': interval_data['collection_id'].nunique(),
                'non_unique_collection_ids': interval_data['collection_id'].value_counts().gt(1).sum(),
                'unique_machine_ids': interval_data['machine_id'].nunique(),
                'sum_avg_cpu': pd.to_numeric(interval_data['average_usage.cpus'], errors='coerce').sum(),
                'sum_avg_memory': pd.to_numeric(interval_data['average_usage.memory'], errors='coerce').sum(),
                'sum_max_cpu': pd.to_numeric(interval_data['maximum_usage.cpus'], errors='coerce').sum(),
                'sum_max_memory': pd.to_numeric(interval_data['maximum_usage.memory'], errors='coerce').sum(),
                'interval_start': current_start
            })
        current_start = current_end
    
    return pd.DataFrame(results)

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create features exactly matching data_utils.py create_features()"""
    # Lag features (1 and 2 periods) for all metrics
    for lag in [1, 2]:
        for metric in ['sum_avg_cpu', 'sum_avg_memory', 'sum_max_cpu', 'sum_max_memory']:
            df[f'{metric}_lag_{lag}'] = df[metric].shift(lag)

    # Rolling statistics (mean and std) with window=2
    for metric in ['sum_avg_cpu', 'sum_avg_memory', 'sum_max_cpu', 'sum_max_memory']:
        df[f'{metric}_rolling_mean'] = df[metric].rolling(window=ROLLING_WINDOW).mean()
        df[f'{metric}_rolling_std'] = df[metric].rolling(window=ROLLING_WINDOW).std()

    # Time-based features
    df['hour_of_day'] = pd.to_datetime(df['interval_start'], unit='s').dt.hour
    df['day_of_week'] = pd.to_datetime(df['interval_start'], unit='s').dt.dayofweek

    # Drop NA values from lag/rolling features - matches training
    return df.dropna().reset_index(drop=True)

def prepare_test_features(df: pd.DataFrame, target_column: str = 'sum_avg_cpu') -> Tuple[pd.DataFrame, pd.Series]:
    """
    Prepare test features EXACTLY like DataPreprocessor.prepare_training_data:
    Keep only structural, time, and lag/rolling features of the target_column.
    Do NOT include raw sum_avg_cpu as a feature; keep it only as target.
    """
    # Structural and time features to keep
    keep_features = [
        'unique_collection_ids',
        'non_unique_collection_ids',
        'unique_machine_ids',
        'hour_of_day',
        'day_of_week',
    ]

    # Include only lag/rolling features of target_column
    keep_features += [col for col in df.columns if col.startswith(target_column + '_')]

    # Extract features and target
    features = df[keep_features]
    target = df[target_column]

    return features, target

def plot_predictions(df: pd.DataFrame, time_col='interval_start', actual_col='sum_avg_cpu', pred_col='sum_avg_cpu_pred'):
    """Visualize actual vs predicted values with time"""
    plt.figure(figsize=(15, 6))
    
    # Convert timestamp to datetime for better x-axis
    df['datetime'] = pd.to_datetime(df[time_col], unit='s')
    
    plt.plot(df['datetime'], df[actual_col], label='Actual', color='blue', linewidth=2)
    plt.plot(df['datetime'], df[pred_col], label='Predicted', color='red', linestyle='--')
    
    plt.title('Actual vs Predicted sum_avg_cpu', fontsize=14)
    plt.xlabel('Time', fontsize=12)
    plt.ylabel('sum_avg_cpu', fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    plt.gca().xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter('%H:%M'))
    
    plt.show()

if __name__ == "__main__":
    print("🚀 Starting federated model evaluation for sum_avg_cpu prediction...")
    
    # 1. Load and preprocess data
    print("⏳ Loading and preprocessing raw data...")
    raw_data = load_and_preprocess_data(new_file_path)
    
    # 2. Create time intervals
    print("⏳ Aggregating into 5-minute intervals...")
    interval_data = create_time_intervals(raw_data)
    
    # 3. Engineer features
    print("⏳ Creating lag and rolling features...")
    features_df = engineer_features(interval_data)
    
    # 4. Prepare test features EXACTLY like training
    print("⏳ Preparing final test features...")
    X_test, y_test = prepare_test_features(features_df)
    
    # 5. Load trained federated model
    print("⏳ Loading global federated model...")
    model = xgb.XGBRegressor()
    model.load_model(model_path)
    
    # 6. Generate predictions
    print("⏳ Generating predictions...")
    features_df.loc[X_test.index, 'sum_avg_cpu_pred'] = model.predict(X_test)
    
    # 7. Calculate evaluation metrics
    mse = mean_squared_error(y_test, features_df.loc[X_test.index, 'sum_avg_cpu_pred'])
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, features_df.loc[X_test.index, 'sum_avg_cpu_pred'])
    r2 = r2_score(y_test, features_df.loc[X_test.index, 'sum_avg_cpu_pred'])
    
    print("\n📊 Model Evaluation Results:")
    print(f"- MSE: {mse:.4f}")
    print(f"- RMSE: {rmse:.4f}")
    print(f"- MAE: {mae:.4f}")
    print(f"- R² Score: {r2:.4f}")
    
    # 8. Save results with all features and predictions
    features_df.to_csv(output_csv, index=False)
    print(f"\n💾 Saved full results to: {output_csv}")
    
    # 9. Visualize results
    print("\n🎨 Generating prediction visualization...")
    plot_predictions(features_df)
    
    print("\n✅ Evaluation complete!")
