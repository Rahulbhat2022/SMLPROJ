import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_csv("train_raw.csv")
y = "increase_stock"
df["workingday"] = (df["weekday"] == 1) & (df["holiday"] == 0)

plt.rcParams.update({"font.size": 10})
out = "SML_project_template/figures/"

work = df[df["workingday"]].groupby("hour_of_day")[y].mean()
other = df[~df["workingday"]].groupby("hour_of_day")[y].mean()
plt.figure(figsize=(3.2, 2.4))
plt.plot(work, marker=".", label="Working day")
plt.plot(other, marker=".", label="Weekend/holiday")
plt.xlabel("Hour of day")
plt.ylabel("Share high demand")
plt.xticks([0, 6, 12, 18, 23])
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig(out + "hour.pdf")

plt.figure(figsize=(3.2, 2.4))
df.groupby("month")[y].mean().plot(kind="bar", color="tab:blue")
plt.xlabel("Month")
plt.ylabel("Share high demand")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(out + "month.pdf")

plt.figure(figsize=(3.2, 2.4))
df.boxplot(column="temp", by=y, grid=False)
plt.suptitle("")
plt.title("")
plt.xticks([1, 2], ["Low", "High"])
plt.xlabel("Demand class")
plt.ylabel("Temperature (°C)")
plt.tight_layout()
plt.savefig(out + "temp.pdf")
