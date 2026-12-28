# Import required libraries
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import pairwise_distances_argmin_min


# Define project directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_DIR = os.path.join(BASE_DIR, "models")

REPORT_DIR = os.path.join(BASE_DIR, "reports")


# Load saved scaler
scaler = joblib.load(
    os.path.join(MODEL_DIR, "scaler.pkl")
)


# Load training dataset with cluster labels
df = pd.read_csv(
    os.path.join(REPORT_DIR, "customer_segments.csv")
)


# Select original clustering features
features = [
    "Annual Income (k$)",
    "Spending Score (1-100)"
]

# Scale training data using saved scaler
X_train = scaler.transform(df[features])


# Calculate cluster centroids
cluster_centroids = []

cluster_labels = sorted(df["Cluster"].unique())

for cluster in cluster_labels:

    # Get points belonging to this cluster
    cluster_points = X_train[
        df["Cluster"].values == cluster
    ]

    # Calculate centroid
    centroid = cluster_points.mean(axis=0)

    cluster_centroids.append(centroid)


# Convert centroids into array
cluster_centroids = np.array(cluster_centroids)


# Function to assign new customer
def predict_customer(income, spending_score):

    # Prepare new customer data
    new_customer = pd.DataFrame({
        "Annual Income (k$)": [income],
        "Spending Score (1-100)": [spending_score]
    })

    # Scale new customer data
    new_scaled = scaler.transform(new_customer)

    # Find nearest cluster centroid
    distances = pairwise_distances_argmin_min(
        new_scaled,
        cluster_centroids
    )

    cluster = cluster_labels[distances[0][0]]

    return cluster


# Test prediction
if __name__ == "__main__":

    income = 80
    spending_score = 75

    result = predict_customer(income, spending_score)

    print("New Customer Prediction")
    print("-----------------------")
    print("Annual Income:", income)
    print("Spending Score:", spending_score)
    print("Assigned Cluster:", result)