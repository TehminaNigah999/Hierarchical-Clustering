# Import required libraries
import os
import joblib
import pandas as pd

from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score

from preprocessing import load_data, preprocess_data


# Define project directories
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    BASE_DIR, "Data", "raw", "Mall_Customers.csv"
)

MODEL_DIR = os.path.join(BASE_DIR, "models")

REPORT_DIR = os.path.join(BASE_DIR, "reports")


# Create directories if they do not exist
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)


# Load dataset
df = load_data(DATA_PATH)


# Preprocess dataset
X, X_scaled, scaler = preprocess_data(df)


# Initialize Hierarchical Clustering
model = AgglomerativeClustering(
    n_clusters=5,
    metric="euclidean",
    linkage="ward"
)


# Train model and generate cluster labels
labels = model.fit_predict(X_scaled)


# Calculate Silhouette Score
score = silhouette_score(X_scaled, labels)


# Add cluster labels to dataset
df["Cluster"] = labels


# Save trained scaler
joblib.dump(
    scaler,
    os.path.join(MODEL_DIR, "scaler.pkl")
)


# Save clustering results
df.to_csv(
    os.path.join(REPORT_DIR, "customer_segments.csv"),
    index=False
)


# Save cluster summary
summary = df.groupby("Cluster").agg({
    "Annual Income (k$)": "mean",
    "Spending Score (1-100)": "mean",
    "Age": "mean",
    "CustomerID": "count"
}).rename(columns={
    "CustomerID": "Number of Customers"
})

summary.to_csv(
    os.path.join(REPORT_DIR, "cluster_summary.csv")
)


# Save evaluation report
with open(
    os.path.join(REPORT_DIR, "evaluation.txt"),
    "w"
) as file:

    file.write("Hierarchical Clustering Evaluation\n")
    file.write("----------------------------------\n")
    file.write("Algorithm: Agglomerative Clustering\n")
    file.write("Linkage: Ward\n")
    file.write("Number of Clusters: 5\n")
    file.write(f"Silhouette Score: {score:.4f}\n")


# Display results
print("Hierarchical Clustering Training Completed!")
print("Number of Clusters:", 5)
print("Silhouette Score:", round(score, 4))

print("\nCluster Distribution:")
print(df["Cluster"].value_counts().sort_index())

print("\nAll reports saved successfully!")
