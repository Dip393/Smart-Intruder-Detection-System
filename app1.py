import os
import pandas as pd
import matplotlib.pyplot as plt

# -----------------------------
# CONFIG
# -----------------------------
LOG_DIR = "compare_logs_cpu 1.1"
OUTPUT_DIR = "results"

os.makedirs(OUTPUT_DIR, exist_ok=True)

MODEL_ORDER = ["YOLOv8n", "YOLOv10n", "YOLO11n", "YOLO12n"]

# -----------------------------
# LOAD PERFORMANCE FILES
# -----------------------------
records = []

for file in os.listdir(LOG_DIR):
    if file.endswith("_perf.csv"):
        model = file.replace("_perf.csv", "")
        path = os.path.join(LOG_DIR, file)

        try:
            df = pd.read_csv(path)
            required_cols = {"fps", "latency_ms", "detections", "intruders"}
            if not required_cols.issubset(df.columns):
                continue

            records.append({
                "Model": model,
                "FPS": df["fps"].mean(),
                "Latency(ms)": df["latency_ms"].mean(),
                "Detections": df["detections"].mean(),
                "Intruders": df["intruders"].mean()
            })

        except Exception as e:
            print(f"Skipping {file}: {e}")

summary = pd.DataFrame(records)

summary["Model"] = pd.Categorical(summary["Model"],
                                  categories=MODEL_ORDER,
                                  ordered=True)
summary = summary.sort_values("Model")

summary.to_csv(os.path.join(OUTPUT_DIR, "performance_summary.csv"), index=False)

# -----------------------------
# IMPROVEMENT CALCULATION
# -----------------------------
baseline = summary[summary["Model"] == "YOLOv8n"].iloc[0]

summary["FPS_Improvement_%"] = (
    (summary["FPS"] - baseline["FPS"]) / baseline["FPS"] * 100
)

summary["Latency_Improvement_%"] = (
    (baseline["Latency(ms)"] - summary["Latency(ms)"]) /
    baseline["Latency(ms)"] * 100
)

summary.to_csv(os.path.join(OUTPUT_DIR, "performance_with_improvement.csv"),
               index=False)

# -----------------------------
# GRAPH 1: FPS COMPARISON (with values)
# -----------------------------
plt.figure(figsize=(7,4))
bars = plt.bar(summary["Model"], summary["FPS"])
plt.ylabel("FPS")
plt.xlabel("YOLO Model")
plt.title("FPS Comparison Across YOLO Versions")
plt.grid(axis="y", linestyle="--", alpha=0.6)

for bar in bars:
    plt.text(bar.get_x() + bar.get_width()/2,
             bar.get_height(),
             f"{bar.get_height():.2f}",
             ha="center", va="bottom", fontsize=9)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "fps_comparison.png"), dpi=300)
plt.close()

# -----------------------------
# GRAPH 2: LATENCY COMPARISON (with values)
# -----------------------------
plt.figure(figsize=(7,4))
bars = plt.bar(summary["Model"], summary["Latency(ms)"])
plt.ylabel("Latency (ms)")
plt.xlabel("YOLO Model")
plt.title("Inference Latency Comparison")
plt.grid(axis="y", linestyle="--", alpha=0.6)

for bar in bars:
    plt.text(bar.get_x() + bar.get_width()/2,
             bar.get_height(),
             f"{bar.get_height():.0f}",
             ha="center", va="bottom", fontsize=9)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "latency_comparison.png"), dpi=300)
plt.close()

# -----------------------------
# GRAPH 3: DETECTION STABILITY (with values)
# -----------------------------
plt.figure(figsize=(7,4))
plt.plot(summary["Model"], summary["Detections"], marker="o")

for i, val in enumerate(summary["Detections"]):
    plt.text(i, val, f"{val:.2f}", ha="center", va="bottom", fontsize=9)

plt.ylabel("Average Face Detections")
plt.xlabel("YOLO Model")
plt.title("Detection Stability Across YOLO Versions")
plt.grid(True, linestyle="--", alpha=0.6)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "detection_stability.png"), dpi=300)
plt.close()

# -----------------------------
# GRAPH 4: FPS vs LATENCY TRADE-OFF (with labels)
# -----------------------------
plt.figure(figsize=(7,4))
plt.scatter(summary["FPS"], summary["Latency(ms)"])

for _, row in summary.iterrows():
    plt.annotate(
        f"{row['Model']}\n({row['FPS']:.1f} FPS, {row['Latency(ms)']:.0f} ms)",
        (row["FPS"], row["Latency(ms)"]),
        textcoords="offset points",
        xytext=(5,5),
        fontsize=8
    )

plt.xlabel("FPS")
plt.ylabel("Latency (ms)")
plt.title("Speed vs Latency Trade-off")
plt.grid(True, linestyle="--", alpha=0.6)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "fps_latency_tradeoff.png"), dpi=300)
plt.close()

# -----------------------------
# GRAPH 5: PERFORMANCE IMPROVEMENT (%)
# -----------------------------
plt.figure(figsize=(7,4))
bars = plt.bar(summary["Model"], summary["FPS_Improvement_%"])
plt.axhline(0, color="black", linewidth=0.8)
plt.ylabel("FPS Improvement (%)")
plt.xlabel("YOLO Model")
plt.title("FPS Improvement Over YOLOv8n")
plt.grid(axis="y", linestyle="--", alpha=0.6)

for bar in bars:
    plt.text(bar.get_x() + bar.get_width()/2,
             bar.get_height(),
             f"{bar.get_height():+.1f}%",
             ha="center", va="bottom", fontsize=9)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "fps_improvement.png"), dpi=300)
plt.close()

# -----------------------------
# GRAPH 6: LATENCY IMPROVEMENT (%)
# -----------------------------
plt.figure(figsize=(7,4))

bars = plt.bar(summary["Model"], summary["Latency_Improvement_%"])
plt.axhline(0, color="black", linewidth=0.8)

plt.ylabel("Latency Improvement (%)")
plt.xlabel("YOLO Model")
plt.title("Latency Improvement Over YOLOv8n")
plt.grid(axis="y", linestyle="--", alpha=0.6)

# annotate bars
for bar in bars:
    value = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width()/2,
        value,
        f"{value:+.1f}%",
        ha="center",
        va="bottom" if value >= 0 else "top",
        fontsize=9
    )

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "latency_improvement.png"), dpi=300)
plt.close()

# -----------------------------
# ACCURACY CALCULATION
# -----------------------------
summary["Accuracy_%"] = (
    (summary["Detections"] - summary["Intruders"]) /
    summary["Detections"] * 100
)

# Accuracy improvement vs YOLOv8n
baseline_acc = summary.loc[summary["Model"] == "YOLOv8n", "Accuracy_%"].values[0]

summary["Accuracy_Improvement_%"] = (
    (summary["Accuracy_%"] - baseline_acc) / baseline_acc * 100
)

# Save updated summary
summary.to_csv(os.path.join(OUTPUT_DIR, "performance_with_accuracy.csv"),
               index=False)
# -----------------------------
# GRAPH 7: ACCURACY COMPARISON
# -----------------------------
plt.figure(figsize=(7,4))
plt.bar(summary["Model"], summary["Accuracy_%"])
plt.ylabel("Recognition Accuracy (%)")
plt.xlabel("YOLO Model")
plt.title("Face Recognition Accuracy Comparison")
plt.grid(axis="y", linestyle="--", alpha=0.6)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "accuracy_comparison.png"), dpi=300)
plt.close()
# -----------------------------
# GRAPH 8: ACCURACY IMPROVEMENT (%)
# -----------------------------
plt.figure(figsize=(7,4))
bars = plt.bar(summary["Model"], summary["Accuracy_Improvement_%"])
plt.axhline(0, color="black", linewidth=0.8)

plt.ylabel("Accuracy Improvement (%)")
plt.xlabel("YOLO Model")
plt.title("Accuracy Improvement Over YOLOv8n")
plt.grid(axis="y", linestyle="--", alpha=0.6)

for bar in bars:
    value = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width()/2,
        value,
        f"{value:+.2f}%",
        ha="center",
        va="bottom" if value >= 0 else "top",
        fontsize=9
    )

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "accuracy_improvement.png"), dpi=300)
plt.close()



print("\n✅ Analysis completed successfully.")
print("📁 Graphs and CSV files saved in /results")
