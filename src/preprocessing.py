# Import required libraries
import pandas as pd
from sklearn.preprocessing import StandardScaler


def load_data(file_path):

    # Load dataset
    df = pd.read_csv(file_path)

    return df


def preprocess_data(df):

    # Select clustering features
    X = df[
        ['Annual Income (k$)', 'Spending Score (1-100)']
    ]

    # Initialize scaler
    scaler = StandardScaler()

    # Scale features
    X_scaled = scaler.fit_transform(X)

    return X, X_scaled, scaler