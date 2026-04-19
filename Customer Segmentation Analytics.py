import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

df = pd.read_csv(r"C:\Users\pr597\Documents\Visual Studio\Mall_Customer.csv")
df.columns = ["CustomerID", "Gender", "Age", "Income", "Spending"]

X = df[["Income", "Spending"]]

wcss = []
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, random_state=42)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)

plt.figure()
plt.plot(range(1, 11), wcss, marker='o', label="WCSS")
plt.title("Elbow Method for Optimal Clusters")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.legend()
plt.grid()
plt.savefig("elbow_method.png")
plt.show()

kmeans = KMeans(n_clusters=5, random_state=42)
df["Cluster"] = kmeans.fit_predict(X)

centers = kmeans.cluster_centers_

cluster_names = {}
for i in range(5):
    income = centers[i][0]
    spending = centers[i][1]

    if income > 70 and spending > 70:
        cluster_names[i] = "Target (High Income, High Spending)"
    elif income > 70 and spending < 40:
        cluster_names[i] = "Careless (High Income, Low Spending)"
    elif income < 40 and spending > 70:
        cluster_names[i] = "Careful (Low Income, High Spending)"
    elif income < 40 and spending < 40:
        cluster_names[i] = "Sensible (Low Income, Low Spending)"
    else:
        cluster_names[i] = "Standard (Average Customers)"

df["Segment"] = df["Cluster"].map(cluster_names)

plt.figure()
colors = ['blue', 'green', 'orange', 'purple', 'cyan']

for i in range(5):
    plt.scatter(
        df[df["Cluster"] == i]["Income"],
        df[df["Cluster"] == i]["Spending"],
        s=50,
        c=colors[i],
        label=cluster_names[i]
    )

plt.scatter(
    centers[:, 0],
    centers[:, 1],
    c='red',
    s=200,
    marker='X',
    label='Centroids'
)

plt.title("Customer Segmentation using K-Means")
plt.xlabel("Annual Income")
plt.ylabel("Spending Score")
plt.legend()
plt.grid()
plt.savefig("customer_segmentation.png")
plt.show()

plt.figure()
plt.hist(df["Age"], bins=10)
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Count")
plt.savefig("age_distribution.png")
plt.show()

plt.figure()
plt.hist(df["Income"], bins=10)
plt.title("Income Distribution")
plt.xlabel("Income")
plt.ylabel("Count")
plt.savefig("income_distribution.png")
plt.show()

plt.figure()
plt.hist(df["Spending"], bins=10)
plt.title("Spending Score Distribution")
plt.xlabel("Spending Score")
plt.ylabel("Count")
plt.savefig("spending_distribution.png")
plt.show()

summary = df.groupby("Segment")[["Income", "Spending"]].mean()

fig, ax = plt.subplots(figsize=(10, 4))
ax.axis('off')

table = ax.table(
    cellText=summary.round(2).values,
    colLabels=summary.columns,
    rowLabels=summary.index,
    loc='center'
)

table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1.2, 1.5)

plt.title("Average Income and Spending per Segment", pad=20)
plt.tight_layout()

plt.savefig("cluster_summary.png", bbox_inches='tight')
plt.show()

df.to_csv(r"C:\Users\pr597\Desktop\final_segmented_customers.csv", index=False)