import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

data = pd.read_csv("feature_adoption_data.csv")

print("Dataset Loaded Successfully")
print(data.head())

print("\nMissing Values:")
print(data.isnull().sum())

print("\nDuplicate Records:")
print(data.duplicated().sum())

data.drop_duplicates(inplace=True)

print(data.info())


def create_segment(row):
    if row["login_frequency"] >= 20 and row["feature_usage_count"] >= 10:
        return "High Adoption"
    elif row["login_frequency"] >= 10:
        return "Medium Adoption"
    else:
        return "Low Adoption"


data["user_segment"] = data.apply(create_segment, axis=1)

print("\nUser Segments:")
print(data["user_segment"].value_counts())


adoption_count = data["feature_adopted"].value_counts()

print("\nFeature Adoption Count:")
print(adoption_count)


adoption_rate = (data["feature_adopted"].sum() / len(data)) * 100

print("\nFeature Adoption Rate:", round(adoption_rate, 2), "%")


retention_analysis = data.groupby("feature_adopted")["retention_status"].mean() * 100

print("\nRetention Analysis:")
print(retention_analysis)


revenue_analysis = data.groupby("feature_adopted")["revenue"].mean()

print("\nRevenue Analysis:")
print(revenue_analysis)


labels = ["Non-Adopters", "Adopters"]

plt.figure(figsize=(6,6))

plt.pie(
    adoption_count.sort_index(),
    labels=labels,
    autopct="%1.1f%%",
    startangle=90,
    wedgeprops={"width":0.4}
)

plt.title("Feature Adoption Distribution")
plt.show()


segment_adoption = data.groupby("user_segment")["feature_adopted"].sum()

plt.figure(figsize=(7,4))

plt.bar(
    segment_adoption.index,
    segment_adoption.values,
    color=["orange","purple","teal"]
)

plt.title("Feature Adoption Across User Segments")
plt.xlabel("User Segment")
plt.ylabel("Number of Adopters")
plt.xticks(rotation=30)

plt.show()


plt.figure(figsize=(6,4))

plt.bar(
    labels,
    retention_analysis.values,
    color=["red","green"]
)

plt.title("Feature Adoption vs Retention")
plt.xlabel("User Category")
plt.ylabel("Retention Rate (%)")
plt.ylim(0,100)

plt.show()


plt.figure(figsize=(8,5))

plt.scatter(
    data["feature_usage_count"],
    data["revenue"],
    c=data["feature_adopted"],
    s=data["login_frequency"]*10,
    alpha=0.6
)

plt.title("Feature Usage vs Revenue Impact")
plt.xlabel("Feature Usage Count")
plt.ylabel("Revenue")

plt.show()


data.to_csv(
    "feature_adoption_powerbi.csv",
    index=False
)

print("\nPower BI Dataset Created Successfully!")
