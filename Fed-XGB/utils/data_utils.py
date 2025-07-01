import pandas as pd
import numpy as np
from typing import Tuple

class DataPreprocessor:
    def __init__(self, interval_length: int = 300, rolling_window: int = 2):
        self.interval_length = interval_length
        self.rolling_window = rolling_window

    def load_and_preprocess(self, filepath: str) -> pd.DataFrame:
        try:
            data = pd.read_csv(filepath)

            if 'start_time' in data.columns:
                data['start_time'] = data['start_time'] / 1e6
            if 'end_time' in data.columns:
                data['end_time'] = data['end_time'] / 1e6

            data = data.sort_values(by='start_time')
            return data

        except Exception as e:
            print(f"Error loading data: {e}")
            raise

    def create_time_intervals(self, data: pd.DataFrame) -> pd.DataFrame:
        results = []
        current_start = data['start_time'].min()
        end_time = data['start_time'].max()

        while current_start < end_time:
            current_end = current_start + self.interval_length
            interval_data = data[
                (data['start_time'] >= current_start) & 
                (data['start_time'] < current_end)
            ]
            if not interval_data.empty:
                row = {
                    'unique_collection_ids': interval_data['collection_id'].nunique(),
                    'non_unique_collection_ids': interval_data['collection_id'].value_counts().gt(1).sum(),
                    'unique_machine_ids': interval_data['machine_id'].nunique(),
                    'sum_avg_cpu': pd.to_numeric(interval_data['average_usage.cpus'], errors='coerce').sum(),
                    'sum_avg_memory': pd.to_numeric(interval_data['average_usage.memory'], errors='coerce').sum(),
                    'sum_max_cpu': pd.to_numeric(interval_data['maximum_usage.cpus'], errors='coerce').sum(),
                    'sum_max_memory': pd.to_numeric(interval_data['maximum_usage.memory'], errors='coerce').sum(),
                    'interval_start': current_start
                }
                results.append(row)
            current_start = current_end

        return pd.DataFrame(results)

    def create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        usage_cols = ['sum_avg_cpu', 'sum_avg_memory', 'sum_max_cpu', 'sum_max_memory']

        # Create lag and rolling features
        for lag in range(1, 3):
            for col in usage_cols:
                df[f'{col}_lag_{lag}'] = df[col].shift(lag)

        for col in usage_cols:
            df[f'{col}_rolling_mean'] = df[col].rolling(window=self.rolling_window).mean()
            df[f'{col}_rolling_std'] = df[col].rolling(window=self.rolling_window).std()

        # Add time-based features
        df['hour_of_day'] = pd.to_datetime(df['interval_start'], unit='s').dt.hour
        df['day_of_week'] = pd.to_datetime(df['interval_start'], unit='s').dt.dayofweek

        return df.dropna().reset_index(drop=True)

    def prepare_training_data(self, df: pd.DataFrame, target_column: str = 'sum_avg_cpu') -> Tuple[pd.DataFrame, pd.Series]:
        """
        Keep only:
        - Structural features (unique IDs)
        - Time features (hour_of_day, day_of_week)
        - Lag/Rolling features ONLY for the target_column
        """
        keep_features = [
            'unique_collection_ids',
            'non_unique_collection_ids',
            'unique_machine_ids',
            'hour_of_day',
            'day_of_week'
        ]

        # Include only lag/rolling features of the target column
        keep_features += [col for col in df.columns if col.startswith(target_column + '_')]

        features = df[keep_features]
        target = df[target_column]

        return features, target

def load_and_preprocess(filepath: str, target_column: str = 'sum_avg_cpu') -> Tuple[pd.DataFrame, pd.Series]:
    preprocessor = DataPreprocessor()
    raw_data = preprocessor.load_and_preprocess(filepath)
    interval_data = preprocessor.create_time_intervals(raw_data)
    features_df = preprocessor.create_features(interval_data)
    return preprocessor.prepare_training_data(features_df, target_column)

def create_batches(data: pd.DataFrame, batch_size: int) -> Tuple[int, list]:
    n_samples = len(data)
    n_batches = n_samples // batch_size + (1 if n_samples % batch_size else 0)
    batch_indices = [
        (i * batch_size, min((i + 1) * batch_size, n_samples)) 
        for i in range(n_batches)
    ]
    return n_batches, batch_indices

def get_features_targets(data: pd.DataFrame, target_column: str, 
                         start_idx: int, end_idx: int) -> Tuple[pd.DataFrame, pd.Series]:
    batch_data = data.iloc[start_idx:end_idx]
    X = batch_data.drop(columns=[target_column])
    y = batch_data[target_column]
    return X, y
