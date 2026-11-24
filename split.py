import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


df = pd.read_csv("training_data_ht2026.csv")
df.info()


df["increase_stock"] = df["increase_stock"].map({
    "low_bike_demand": 0,
    "high_bike_demand": 1,
})


train_df, holdout_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df["increase_stock"])

train_df.to_csv("train.csv", index=False)
holdout_df.to_csv("holdout.csv", index=False)
