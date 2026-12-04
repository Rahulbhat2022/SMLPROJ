import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("train_raw.csv")
y = "increase_stock"   # already 0 = low, 1 = high
df["workingday"] = (df["weekday"] == 1) & (df["holiday"] == 0)

print("Rows:", len(df))
print("Share of high demand overall:", round(df[y].mean(), 3))

numerical = ["temp", "dew", "humidity", "precip", "snow", "snowdepth",
             "windspeed", "cloudcover", "visibility"]
categorical = ["hour_of_day", "day_of_week", "month",
               "holiday", "weekday", "summertime"]
print("Numerical:", numerical)
print("Categorical:", categorical)

print("Unique values of snow:", df["snow"].unique())
print("weekday equals day_of_week < 5:", (df["weekday"] == (df["day_of_week"] < 5)).all())
print("Correlation of dew with temp:", round(df["dew"].corr(df["temp"]), 2))
print("Months present:", sorted(df["month"].unique().tolist()))

df.groupby("hour_of_day")[y].mean().plot(kind="bar", title="Hour of day (all days)")
plt.ylabel("Share high demand")
plt.savefig("plots/eda_hour.pdf", bbox_inches="tight")
plt.show()

work = df[df["workingday"]].groupby("hour_of_day")[y].mean()
other = df[~df["workingday"]].groupby("hour_of_day")[y].mean()
plt.plot(work, label="Working day")
plt.plot(other, label="Weekend/holiday")
plt.title("Hour of day, split by working day")
plt.xlabel("Hour")
plt.ylabel("Share high demand")
plt.legend()
plt.savefig("plots/eda_hour_workingday.pdf", bbox_inches="tight")
plt.show()

df.groupby("day_of_week")[y].mean().plot(kind="bar", title="Day of week (0 = Monday)")
plt.ylabel("Share high demand")
plt.savefig("plots/eda_day_of_week.pdf", bbox_inches="tight")
plt.show()

df.groupby("month")[y].mean().plot(kind="bar", title="Month")
plt.ylabel("Share high demand")
plt.savefig("plots/eda_month.pdf", bbox_inches="tight")
plt.show()

df["group"] = "Weekend"
df.loc[df["workingday"], "group"] = "Working day"
df.loc[df["holiday"] == 1, "group"] = "Holiday"
table = df.groupby("group")[y].agg(["sum", "count", "mean"])
print(table)

table["mean"].plot(kind="bar", title="Working day vs holiday vs weekend")
plt.ylabel("Share high demand")
plt.savefig("plots/eda_daytype.pdf", bbox_inches="tight")
plt.show()

df["rain"] = df["precip"] > 0
df["snow_on_ground"] = df["snowdepth"] > 0
print(df.groupby("rain")[y].agg(["sum", "count", "mean"]))
print()
print(df.groupby("snow_on_ground")[y].agg(["sum", "count", "mean"]))

day = df[df["hour_of_day"].between(8, 19)]
print(day.groupby("rain")[y].agg(["sum", "count", "mean"]))

df.boxplot(column="temp", by=y)
plt.suptitle("")
plt.title("Temperature by demand class")
plt.xticks([1, 2], ["Low", "High"])
plt.xlabel("")
plt.ylabel("Temperature (°C)")
plt.savefig("plots/eda_temp.pdf", bbox_inches="tight")
plt.show()

df.boxplot(column="humidity", by=y)
plt.suptitle("")
plt.title("Humidity by demand class")
plt.xticks([1, 2], ["Low", "High"])
plt.xlabel("")
plt.ylabel("Humidity (%)")
plt.savefig("plots/eda_humidity.pdf", bbox_inches="tight")
plt.show()
