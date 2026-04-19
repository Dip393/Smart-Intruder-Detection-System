import os
import pandas as pd

# Folder containing the CSV logs
LOG_DIR = "compare_logs_cpu"

# List of YOLO models to analyze
models = [
    "YOLOv8n",
    "YOLOv10n",
    "YOLO11n",
    "YOLO12n"
]

def load_stats(model_name):
    file = os.path.join(LOG_DIR, f"{model_name}_perf.csv")
    if not os.path.exists(file):
        print(f"❌ Missing CSV: {file}")
        return None
    
    df = pd.read_csv(file)
    # Clean & average stats
    avg_fps = df["fps"].mean()
    avg_latency = df["latency_ms"].mean()
    avg_detect = df["detections"].mean()
    avg_intruder = df["intruders"].mean()

    return {
        "model": model_name,
        "fps": avg_fps,
        "latency": avg_latency,
        "detections": avg_detect,
        "intruders": avg_intruder
    }

# Load data for all models
stats = [load_stats(m) for m in models if load_stats(m) is not None]

# Convert to DataFrame
df = pd.DataFrame(stats)

# Sort by speed (high FPS)
df = df.sort_values(by="fps", ascending=False)

print("\n========================")
print(" YOLO PERFORMANCE TABLE ")
print("========================\n")
print(df.to_string(index=False))

# ---------------------------
# Improvement Calculation
# ---------------------------

baseline = df[df["model"] == "YOLOv8n"].iloc[0]  # baseline model

print("\n============================")
print(" IMPROVEMENT CALCULATIONS ")
print("============================\n")

for _, row in df.iterrows():
    model = row["model"]
    if model == "YOLOv8n":
        continue
    
    fps_imp = ((row["fps"] - baseline["fps"]) / baseline["fps"]) * 100
    lat_imp = ((baseline["latency"] - row["latency"]) / baseline["latency"]) * 100

    print(f"→ {model} vs YOLOv8n:")
    print(f"   FPS Improvement:     {fps_imp:.2f}%")
    print(f"   Latency Improvement: {lat_imp:.2f}%\n")

print("Done.")
