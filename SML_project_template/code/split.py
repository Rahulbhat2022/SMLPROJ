import pandas as pd
from sklearn.model_selection import train_test_split


df = pd.read_csv("training_data_ht2026.csv")
df.info()


df["increase_stock"] = df["increase_stock"].map({
    "low_bike_demand": 0,
    "high_bike_demand": 1,
})


train_df, holdout_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df["increase_stock"])

train_df.to_csv("train_raw.csv", index=False)# for the eda

categories = ["hour_of_day", "day_of_week", "month"]
train_df = pd.get_dummies(train_df, columns=categories, dtype=int)
holdout_df = pd.get_dummies(holdout_df, columns=categories, dtype=int)
holdout_df = holdout_df.reindex(columns=train_df.columns, fill_value=0)

train_df.to_csv("train.csv", index=False)
holdout_df.to_csv("holdout.csv", index=False)
