
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from datetime import datetime, timedelta
import random

# STEP 0: Seed for reproducibility
np.random.seed(42)
random.seed(42)

# STEP 1: Generate synthetic dataset (~5000 rows, 7 days)
#         with a deliberate Monday anomaly

N = 5000
device_types = ["mobile", "desktop", "tablet", "smart_tv"]
start_date = datetime(2024, 4, 1)   # Monday

rows = []
for i in range(N):
    # Spread events across 7 days
    day_offset = np.random.randint(0, 7)
    ts = start_date + timedelta(
        days=day_offset,
        hours=int(np.random.randint(0, 24)),
        minutes=int(np.random.randint(0, 60)),
        seconds=int(np.random.randint(0, 60)),
    )
    day_of_week = ts.weekday()          # 0 = Monday … 6 = Sunday

    device = np.random.choice(device_types, p=[0.50, 0.25, 0.15, 0.10])
    was_recommended = np.random.choice([0, 1], p=[0.40, 0.60])

    # Normal watch duration: ~1800 s (30 min) ± noise
    base_duration = 1800 + np.random.normal(0, 300)

    # ── BAKE IN MONDAY ANOMALY ──────────────────────────────────────────
    # On Mondays (day_of_week == 0):
    # Mobile users see very short sessions (users check quickly, leave)
    # was_recommended items perform especially poorly
    if day_of_week == 0:
        if device == "mobile":
            base_duration *= 0.30          # 70 % drop on mobile
        if was_recommended == 1:
            base_duration *= 0.50          # recommended content also tanks
        base_duration += np.random.normal(0, 100)


    watch_duration_seconds = max(30, base_duration)   # floor at 30 s

    rows.append({
        "timestamp":              ts,
        "user_id":                f"U{np.random.randint(1000, 9999)}",
        "content_id":             f"C{np.random.randint(100, 999)}",
        "watch_duration_seconds": round(watch_duration_seconds, 1),
        "device_type":            device,
        "was_recommended":        was_recommended,
    })

df = pd.DataFrame(rows)
print(f"Dataset shape: {df.shape}")
print(df.head())

# ─────────────────────────────────────────────
# STEP 2: Parse timestamp → hour, day_of_week, is_weekend
# ─────────────────────────────────────────────

df["timestamp"]    = pd.to_datetime(df["timestamp"])
df["hour"]         = df["timestamp"].dt.hour
df["day_of_week"]  = df["timestamp"].dt.dayofweek          # 0=Mon … 6=Sun
df["day_name"]     = df["timestamp"].dt.day_name()
df["is_weekend"]   = df["day_of_week"].isin([5, 6]).astype(int)

print("\nFeature sample:")
print(df[["timestamp", "hour", "day_of_week", "day_name", "is_weekend"]].head(10))

# ─────────────────────────────────────────────
# STEP 3: Plot average watch_duration_seconds by day_of_week
# ─────────────────────────────────────────────

DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

avg_by_day = (
    df.groupby("day_name")["watch_duration_seconds"]
    .mean()
    .reindex(DAY_ORDER)
    .reset_index()
)
avg_by_day.columns = ["day_name", "avg_watch_seconds"]

print("\nAverage watch duration by day:")
print(avg_by_day.to_string(index=False))

colors = ["#e74c3c" if d == "Monday" else "#3498db" for d in avg_by_day["day_name"]]

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Task 03 · The Model That Hated Mondays", fontsize=14, fontweight="bold")

# ── Chart 1: avg watch duration by day ──────
ax1 = axes[0]
bars = ax1.bar(avg_by_day["day_name"], avg_by_day["avg_watch_seconds"], color=colors, edgecolor="white")
ax1.set_title("Avg Watch Duration by Day of Week")
ax1.set_xlabel("Day")
ax1.set_ylabel("Avg Watch Duration (seconds)")
ax1.set_xticklabels(avg_by_day["day_name"], rotation=35, ha="right")
ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
for bar in bars:
    ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 10,
             f"{bar.get_height():.0f}", ha="center", va="bottom", fontsize=8)
ax1.set_ylim(0, avg_by_day["avg_watch_seconds"].max() * 1.15)

# ── Chart 2: Monday vs others — by device_type ──
ax2 = axes[1]
df["is_monday"] = (df["day_of_week"] == 0).map({True: "Monday", False: "Other Days"})
device_day = df.groupby(["is_monday", "device_type"])["watch_duration_seconds"].mean().unstack()
device_day.plot(kind="bar", ax=ax2, colormap="Set2", edgecolor="white")
ax2.set_title("Avg Watch Duration: Monday vs Others\nby Device Type")
ax2.set_xlabel("Day Group")
ax2.set_ylabel("Avg Watch Duration (seconds)")
ax2.set_xticklabels(device_day.index, rotation=0)
ax2.legend(title="Device", fontsize=8)

# ── Chart 3: Monday vs others — by was_recommended ──
ax3 = axes[2]
rec_day = df.groupby(["is_monday", "was_recommended"])["watch_duration_seconds"].mean().unstack()
rec_day.columns = ["Not Recommended", "Recommended"]
rec_day.plot(kind="bar", ax=ax3, color=["#95a5a6", "#e67e22"], edgecolor="white")
ax3.set_title("Avg Watch Duration: Monday vs Others\nby Recommendation Flag")
ax3.set_xlabel("Day Group")
ax3.set_ylabel("Avg Watch Duration (seconds)")
ax3.set_xticklabels(rec_day.index, rotation=0)
ax3.legend(title="was_recommended", fontsize=8)

plt.tight_layout()
plt.savefig("monday_anomaly.png", dpi=150, bbox_inches="tight")
plt.show()
print("\nPlot saved as monday_anomaly.png")

# ─────────────────────────────────────────────
# STEP 4: Numeric correlation check (shown in code)
# ─────────────────────────────────────────────

monday_df  = df[df["day_of_week"] == 0]
other_df   = df[df["day_of_week"] != 0]

print("\n── Monday vs Other Days ─────────────────────────────")
print(f"Monday   avg watch: {monday_df['watch_duration_seconds'].mean():.1f} s")
print(f"Other    avg watch: {other_df['watch_duration_seconds'].mean():.1f} s")
print(f"Drop     : {(1 - monday_df['watch_duration_seconds'].mean() / other_df['watch_duration_seconds'].mean()) * 100:.1f} %")

print("\n── Monday breakdown by device_type ─────────────────")
print(monday_df.groupby("device_type")["watch_duration_seconds"].mean().round(1).to_string())

print("\n── Monday breakdown by was_recommended ─────────────")
print(monday_df.groupby("was_recommended")["watch_duration_seconds"].mean().round(1).to_string())

print("\n── Other days breakdown by device_type ─────────────")
print(other_df.groupby("device_type")["watch_duration_seconds"].mean().round(1).to_string())

print("\n── Other days breakdown by was_recommended ──────────")
print(other_df.groupby("was_recommended")["watch_duration_seconds"].mean().round(1).to_string())


print("\nScript complete. See monday_anomaly.png for visualisations.")