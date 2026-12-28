# Hierarchical Clustering – Customer Segmentation

## Project Overview
This project applies **Hierarchical Clustering** to segment mall customers based on their annual income and spending score.

The objective is to identify customer groups with similar spending behaviors and provide useful insights for customer segmentation.

## Dataset
- Dataset: Mall Customers
- Total Records: 200
- Features used:
  - Annual Income (k$)
  - Spending Score (1–100)

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- SciPy
- Joblib

## Machine Learning Algorithm
- Agglomerative Hierarchical Clustering
- Linkage Method: Ward
- Distance Metric: Euclidean
- Optimal Number of Clusters: 5

## Model Evaluation
**Silhouette Score: 0.5538**

The model was evaluated using silhouette scores for different cluster counts. Five clusters achieved the highest score among the tested values.

## Customer Segments

| Cluster | Customer Profile |
|---|---|
| 0 | High Income, Low Spending |
| 1 | High Income, High Spending |
| 2 | Average Income, Average Spending |
| 3 | Low Income, High Spending |
| 4 | Low Income, Low Spending |

## New Customer Prediction
The project includes a prediction script that assigns a new customer to the nearest cluster centroid.

Example:
- Annual Income: 80
- Spending Score: 75
- Assigned Cluster: 1

Note: This is a nearest-centroid approximation because Agglomerative Clustering does not directly support prediction on unseen samples.

## Project Structure
```text
Hierarchical-Clustering/
│
├── Data/
│   ├── raw/
│   └── processed/
│
├── models/
│   └── scaler.pkl
│
├── reports/
│   ├── customer_segments.csv
│   ├── cluster_summary.csv
│   └── evaluation.txt
│
├── src/
│   ├── preprocessing.py
│   ├── train.py
│   └── predict.py
│
├── notebooks/
│   └── hierarchical_clustering.ipynb
│
├── requirements.txt
└── README.md
```

## How to Run

1. Clone this repository.
2. Install dependencies:

```bash
python -m pip install -r requirements.txt
```

3. Train the model:

```bash
python src/train.py
```

4. Predict a new customer:

```bash
python src/predict.py
```

## Conclusion
The project successfully groups 200 mall customers into five segments using Agglomerative Hierarchical Clustering, achieving a silhouette score of 0.5538.