# database.py
import os
import json
import pandas as pd
from datetime import datetime

class DatabaseManager:
    def __init__(self):
        self.data_dir = "data"
        os.makedirs(self.data_dir, exist_ok=True)

        self.user_file = os.path.join(self.data_dir, "registered_users.json")
        self.access_log_file = os.path.join(self.data_dir, "access_logs.csv")
        self.alert_log_file = os.path.join(self.data_dir, "alert_logs.csv")

        self._init_files()

    # ---------- INITIALIZATION ----------
    def _init_files(self):
        """Create default files if they don't exist."""
        if not os.path.exists(self.user_file):
            with open(self.user_file, "w") as f:
                json.dump({}, f, indent=4)

        if not os.path.exists(self.access_log_file):
            cols = ["Time", "Name", "Status", "Mask_Status", "Location"]
            pd.DataFrame(columns=cols).to_csv(self.access_log_file, index=False)

        if not os.path.exists(self.alert_log_file):
            cols = ["Time", "Alert_Type", "Name", "Confidence", "Location", 
                    "Mask_Status", "Image_Path", "Alert_Status"]
            pd.DataFrame(columns=cols).to_csv(self.alert_log_file, index=False)

    # ---------- USERS ----------
    def get_registered_users(self):
        """Load all registered users from JSON."""
        try:
            with open(self.user_file, "r") as f:
                users = json.load(f)
            return users
        except:
            return {}

    def register_user(self, name, relation, image_paths, access_level="authorized"):
        """Register new user with images."""
        users = self.get_registered_users()
        user_id = f"{name}_{datetime.now().strftime('%Y%m%d%H%M%S')}"
        users[user_id] = {
            "name": name,
            "relation": relation,
            "image_paths": image_paths,
            "access_level": access_level,
            "registered_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        with open(self.user_file, "w") as f:
            json.dump(users, f, indent=4)
        return user_id

    def delete_user(self, user_id):
        """Delete user by ID."""
        users = self.get_registered_users()
        if user_id in users:
            del users[user_id]
            with open(self.user_file, "w") as f:
                json.dump(users, f, indent=4)
            return True
        return False

    # ---------- ACCESS LOG ----------
    def log_access(self, name, status, mask_status, location):
        """Append access event to log."""
        df = pd.read_csv(self.access_log_file)
        row = {
            "Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Name": name,
            "Status": status,
            "Mask_Status": mask_status,
            "Location": location
        }
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
        df.to_csv(self.access_log_file, index=False)

    def get_access_logs(self):
        """Return access logs DataFrame."""
        try:
            df = pd.read_csv(self.access_log_file)
            return df
        except:
            return pd.DataFrame(columns=["Time", "Name", "Status", "Mask_Status", "Location"])

    # ---------- ALERT LOG ----------
    def log_alert(self, alert_type, name, confidence, location, mask_status="Unknown", image_path="", status="PENDING"):
        """Append alert event to alert log."""
        df = pd.read_csv(self.alert_log_file)

        # ensure all columns exist
        for col in ["Time", "Alert_Type", "Name", "Confidence", "Location", "Mask_Status", "Image_Path", "Alert_Status"]:
            if col not in df.columns:
                df[col] = ""

        row = {
            "Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Alert_Type": alert_type,
            "Name": name,
            "Confidence": f"{float(confidence):.2f}" if confidence else "",
            "Location": location,
            "Mask_Status": mask_status,
            "Image_Path": image_path,
            "Alert_Status": status
        }

        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
        df.to_csv(self.alert_log_file, index=False)

    def get_alert_logs(self):
        """Return alert logs DataFrame."""
        try:
            df = pd.read_csv(self.alert_log_file)
            # Add missing columns dynamically
            for col in ["Image_Path", "Alert_Status"]:
                if col not in df.columns:
                    df[col] = ""
            return df
        except:
            return pd.DataFrame(columns=["Time", "Alert_Type", "Name", "Confidence", "Location", 
                                         "Mask_Status", "Image_Path", "Alert_Status"])

    # ---------- STATS ----------
    def get_stats(self):
        """Return summary metrics."""
        try:
            access_df = pd.read_csv(self.access_log_file)
            alert_df = pd.read_csv(self.alert_log_file)
            users = self.get_registered_users()

            authorized_users = len(users)
            total_detections = len(access_df)
            access_granted = (access_df["Status"] == "ACCESSED").sum() if "Status" in access_df else 0
            access_denied = (access_df["Status"] == "DENIED").sum() if "Status" in access_df else 0
            recent_alerts = len(alert_df.tail(10))
            mask_compliance = 0.0

            if not access_df.empty and "Mask_Status" in access_df.columns:
                mask_ok = (access_df["Mask_Status"].str.lower() == "masked").sum()
                mask_compliance = mask_ok / len(access_df)

            return {
                "authorized_users": authorized_users,
                "total_detections": total_detections,
                "access_granted": access_granted,
                "access_denied": access_denied,
                "recent_alerts": recent_alerts,
                "mask_compliance": round(mask_compliance, 2)
            }
        except Exception as e:
            print(f"⚠️ Stats calculation failed: {e}")
            return {
                "authorized_users": 0,
                "total_detections": 0,
                "access_granted": 0,
                "access_denied": 0,
                "recent_alerts": 0,
                "mask_compliance": 0.0
            }
