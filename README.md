```python
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

df = pd.read_csv("Mall_Customers.csv")
print("Shape:", df.shape)
print("Columns:", df.columns.tolist())
print(df.head())
print(df.describe())

X = df[["Annual Income (k$)", "Spending Score (1-100)"]].values
inertias = []
sil_scores = []
for k in range(2, 11):
    km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42)
    labels = km.fit_predict(X)
    inertias.append((k, round(km.inertia_, 2)))
    sil_scores.append((k, round(silhouette_score(X, labels), 3)))

print("Inertias:", inertias)
print("Silhouette scores:", sil_scores)

km5 = KMeans(n_clusters=5, init="k-means++", n_init=10, random_state=42)
df["Cluster"] = km5.fit_predict(X)
summary = df.groupby("Cluster")[["Age", "Annual Income (k$)", "Spending Score (1-100)"]].agg(["count", "mean"])
print(summary)
print("Centroids:\n", np.round(km5.cluster_centers_, 2))


```

```text
Shape: (200, 5)
Columns: ['CustomerID', 'Gender', 'Age', 'Annual Income (k$)', 'Spending Score (1-100)']
   CustomerID  Gender  Age  Annual Income (k$)  Spending Score (1-100)
0           1    Male   19                  15                      39
1           2    Male   21                  15                      81
2           3  Female   20                  16                       6
3           4  Female   23                  16                      77
4           5  Female   31                  17                      40
       CustomerID         Age  Annual Income (k$)  Spending Score (1-100)
count  200.000000  200.000000          200.000000              200.000000
mean   100.500000   38.850000           60.560000               50.200000
std     57.879185   13.969007           26.264721               25.823522
min      1.000000   18.000000           15.000000                1.000000
25%     50.750000   28.750000           41.500000               34.750000
50%    100.500000   36.000000           61.500000               50.000000
75%    150.250000   49.000000           78.000000               73.000000
max    200.000000   70.000000          137.000000               99.000000
Inertias: [(2, 181363.6), (3, 106348.37), (4, 73679.79), (5, 44448.46), (6, 37233.81), (7, 30241.34), (8, 25036.42), (9, 21916.79), (10, 20072.07)]
Silhouette scores: [(2, 0.297), (3, 0.468), (4, 0.493), (5, 0.554), (6, 0.54), (7, 0.529), (8, 0.455), (9, 0.456), (10, 0.441)]
          Age            Annual Income (k$)            Spending Score (1-100)           
        count       mean              count       mean                  count       mean
Cluster                                                                                 
0          81  42.716049                 81  55.296296                     81  49.518519
1          39  32.692308                 39  86.538462                     39  82.128205
2          22  25.272727                 22  25.727273                     22  79.363636
3          35  41.114286                 35  88.200000                     35  17.114286
4          23  45.217391                 23  26.304348                     23  20.913043
Centroids:
 [[55.3  49.52]
 [86.54 82.13]
 [25.73 79.36]
 [88.2  17.11]
 [26.3  20.91]]


```

```python
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans

df = pd.read_csv("Mall_Customers.csv")
X = df[["Annual Income (k$)", "Spending Score (1-100)"]].values

km5 = KMeans(n_clusters=5, init="k-means++", n_init=10, random_state=42)
df["Cluster"] = km5.fit_predict(X)
centroids = km5.cluster_centers_

plt.figure(figsize=(8, 5))
colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
for c in range(5):
    sub = df[df["Cluster"] == c]
    plt.scatter(
        sub["Annual Income (k$)"],
        sub["Spending Score (1-100)"],
        s=55,
        c=colors[c],
        label=f"Cluster {c} (n={len(sub)})",
        alpha=0.8,
    )

plt.scatter(
    centroids[:, 0],
    centroids[:, 1],
    s=220,
    c="black",
    marker="X",
    label="Centroids",
)
plt.title("Customer Segmentation via K-Means Clustering (k = 5)")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.legend(loc="best")
plt.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig("kmeans_clusters.png", dpi=150)
print("Saved kmeans_clusters.png")


```

```text
Saved kmeans_clusters.png


```

## AIM

To write a program to implement the **K-Means Clustering** algorithm for **Customer Segmentation** using `Mall_Customers.csv` (200 customer records with `CustomerID`, `Gender`, `Age`, `Annual Income (k$)`, and `Spending Score (1-100)`).

## Equipments Required

* **Hardware:** PCs
* **Software:** Anaconda – Python 3.7+ Installation / Jupyter Notebook (with `pandas`, `numpy`, `matplotlib`, and `scikit-learn`)

## Algorithm

1. **Import Libraries:** Load `pandas`, `numpy`, `matplotlib.pyplot`, `KMeans`, and `silhouette_score`.
2. **Load & Inspect Dataset:** Read `Mall_Customers.csv` and select the segmentation features (`Annual Income (k$)` and `Spending Score (1-100)`).
3. **Determine Optimal Clusters ($k$):** Compute Within-Cluster Sum of Squares (WCSS / inertia) and Silhouette Scores across candidate values of $k$ (e.g., $k = 2$ to $10$), confirming $k = 5$ as the optimal elbow and highest silhouette score ($0.554$).
4. **Fit K-Means Model:** Initialize `KMeans(n_clusters=5, init="k-means++", n_init=10, random_state=42)` and fit it to the feature matrix.
5. **Analyze & Visualize Segments:** Assign cluster labels to each customer, compute cluster centroids and mean profiles, and plot the resulting customer segments.

## Program

```python
/*
Program to implement the K Means Clustering for Customer Segmentation.
Developed by: Darshan J
RegisterNumber: 212224020008
*/

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def main() -> None:
    df = pd.read_csv("Mall_Customers.csv")
    print("Dataset Shape:", df.shape)
    print(df.head())

    features = ["Annual Income (k$)", "Spending Score (1-100)"]
    X = df[features].values

    print("\nElbow & Silhouette Analysis (k = 2 to 10):")
    for k in range(2, 11):
        km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42)
        labels = km.fit_predict(X)
        sil = silhouette_score(X, labels)
        print(f"  k={k:2d} -> Inertia (WCSS): {km.inertia_:10.2f} | Silhouette Score: {sil:.3f}")

    optimal_k = 5
    kmeans = KMeans(
        n_clusters=optimal_k,
        init="k-means++",
        n_init=10,
        random_state=42,
    )
    df["Cluster"] = kmeans.fit_predict(X)

    print("\nCluster Centroids [Annual Income (k$), Spending Score (1-100)]:")
    for idx, centroid in enumerate(kmeans.cluster_centers_):
        print(f"  Cluster {idx}: ({centroid[0]:.2f}, {centroid[1]:.2f})")

    summary = df.groupby("Cluster")[["Age", "Annual Income (k$)", "Spending Score (1-100)"]].agg(
        Count=("CustomerID", "count"),
        Mean_Age=("Age", "mean"),
        Mean_Income=("Annual Income (k$)", "mean"),
        Mean_Spending=("Spending Score (1-100)", "mean"),
    )
    print("\nCluster Summary:")
    print(summary.round(2))

    plt.figure(figsize=(8, 5))
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
    for c in range(optimal_k):
        sub = df[df["Cluster"] == c]
        plt.scatter(
            sub["Annual Income (k$)"],
            sub["Spending Score (1-100)"],
            s=55,
            c=colors[c],
            label=f"Cluster {c} (n={len(sub)})",
            alpha=0.8,
        )

    plt.scatter(
        kmeans.cluster_centers_[:, 0],
        kmeans.cluster_centers_[:, 1],
        s=220,
        c="black",
        marker="X",
        label="Centroids",
    )
    plt.title("K Means Clustering for Customer Segmentation (k = 5)")
    plt.xlabel("Annual Income (k$)")
    plt.ylabel("Spending Score (1-100)")
    plt.legend(loc="best")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig("kmeans_clusters.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()

```

## Output
<img width="1200" height="750" alt="image" src="https://github.com/user-attachments/assets/0a42051d-5b39-41c8-a3fb-b9a29b66bd8a" />

```text
K Means Clustering for Customer Segmentation

Dataset Shape: (200, 5)
   CustomerID  Gender  Age  Annual Income (k$)  Spending Score (1-100)
0           1    Male   19                  15                      39
1           2    Male   21                  15                      81
2           3  Female   20                  16                       6
3           4  Female   23                  16                      77
4           5  Female   31                  17                      40

Elbow & Silhouette Analysis (k = 2 to 10):
  k= 2 -> Inertia (WCSS):  181363.60 | Silhouette Score: 0.297
  k= 3 -> Inertia (WCSS):  106348.37 | Silhouette Score: 0.468
  k= 4 -> Inertia (WCSS):   73679.79 | Silhouette Score: 0.493
  k= 5 -> Inertia (WCSS):   44448.46 | Silhouette Score: 0.554
  k= 6 -> Inertia (WCSS):   37233.81 | Silhouette Score: 0.540
  k= 7 -> Inertia (WCSS):   30241.34 | Silhouette Score: 0.529
  k= 8 -> Inertia (WCSS):   25036.42 | Silhouette Score: 0.455
  k= 9 -> Inertia (WCSS):   21916.79 | Silhouette Score: 0.456
  k=10 -> Inertia (WCSS):   20072.07 | Silhouette Score: 0.441

Cluster Centroids [Annual Income (k$), Spending Score (1-100)]:
  Cluster 0: (55.30, 49.52)
  Cluster 1: (86.54, 82.13)
  Cluster 2: (25.73, 79.36)
  Cluster 3: (88.20, 17.11)
  Cluster 4: (26.30, 20.91)

Cluster Summary:
         Count  Mean_Age  Mean_Income  Mean_Spending
Cluster                                              
0           81     42.72        55.30          49.52
1           39     32.69        86.54          82.13
2           22     25.27        25.73          79.36
3           35     41.11        88.20          17.11
4           23     45.22        26.30          20.91

```

| Cluster | Count | Mean Age | Mean Income (k$) | Mean Spending Score | Segment Profile |
| --- | --- | --- | --- | --- | --- |
| **0** | 81 | 42.72 | 55.30 | 49.52 | Average income, moderate spending (core mainstream group) |
| **1** | 39 | 32.69 | 86.54 | 82.13 | High income, high spending (prime/VIP targets) |
| **2** | 22 | 25.27 | 25.73 | 79.36 | Low income, high spending (younger value/impulse buyers) |
| **3** | 35 | 41.11 | 88.20 | 17.11 | High income, low spending (cautious/under-engaged affluent group) |
| **4** | 23 | 45.22 | 26.30 | 20.91 | Low income, low spending (budget-conscious group) |

## Result

Thus the program to implement the K Means Clustering for Customer Segmentation is written and verified using python programming.
