import streamlit as st
import cv2
import numpy as np
import pandas as pd
import time
import os
import json
from datetime import datetime
from PIL import Image

st.set_page_config(
    page_title="Smart Home Surveillance",
    page_icon="🏠",
    layout="wide",
)


# Import dependencies
try:
    from database import DatabaseManager
    from surveillance_system import HybridSurveillanceSystem
    from email_notifier import EmailNotifier
except ImportError as e:
    st.error(f"Import Error: {e}")


class SurveillanceStreamlitApp:
    def __init__(self):
        # Always define defaults first — this runs even if imports fail
        self.db = None
        self.surveillance_system = None
        self.email_notifier = None

        # ✅ Initialize Streamlit session state variables EARLY
        if "current_page" not in st.session_state:
            st.session_state["current_page"] = "dashboard"
        if "surveillance_active" not in st.session_state:
            st.session_state["surveillance_active"] = False
        if "email_configured" not in st.session_state:
            st.session_state["email_configured"] = False
        if "camera_index" not in st.session_state:
            st.session_state["camera_index"] = 0
        if "grant_person" not in st.session_state:
            st.session_state["grant_person"] = ""
        if "admin_display" not in st.session_state:
            st.session_state["admin_display"] = "Admin"

        # ✅ Now safely attempt initialization
        try:
            from database import DatabaseManager
            from surveillance_system import HybridSurveillanceSystem
            from email_notifier import EmailNotifier

            self.db = DatabaseManager()
            self.surveillance_system = HybridSurveillanceSystem(self.db)
            self.email_notifier = EmailNotifier()

        except Exception as e:
            st.error(f"Initialization Error: {e}")



    def init_session_state(self):
        defaults = {
            "surveillance_active": False,
            "current_page": "dashboard",
            "email_configured": False,
            "camera_index": 0,
            "grant_person": "",
            "admin_display": None,
        }
        for k, v in defaults.items():
            if k not in st.session_state:
                st.session_state[k] = v

    def setup_page(self):
        # Page config is already set globally at top of script
        st.markdown(
            """
        <style>
        .main-header { font-size: 2.3rem; color: #1f77b4; text-align: center; margin-bottom: 1rem; }
        .alert-box { background-color: #fff5f5; border-left: 6px solid #ff6b6b; padding: 10px; border-radius: 6px; margin: 10px 0; }
        .success-box { background-color: #eaffea; border-left: 6px solid #00cc00; padding: 10px; border-radius: 6px; margin: 10px 0; }
        .rejected-box { background-color: #ffd4d4; border-left: 8px solid #a80000; color:#4a0000; padding: 10px; border-radius: 8px; margin: 10px 0; font-weight:500; }
        .granted-box { background-color: #d8f5d0; border-left: 6px solid #1f8b24; padding: 10px; border-radius: 6px; margin: 10px 0; }
        .chip { display:inline-block; padding:2px 8px; margin-left:6px; border-radius:12px; background:#eee; font-size:0.8rem;}
        .chip-danger { background:#ffcccc; color:#900;}
        .chip-ok { background:#ccffcc; color:#060;}
        </style>
        """,
            unsafe_allow_html=True,
        )

        # derive admin name
        if not st.session_state.get("admin_display"):
            try:
                admin_email = self.email_notifier.config.get("admin_email")
                if admin_email:
                    st.session_state.admin_display = admin_email.split("@")[0]
                else:
                    st.session_state.admin_display = "Admin"
            except Exception:
                st.session_state.admin_display = "Admin"

    def sidebar(self):
        st.sidebar.title("🏠 Smart Surveillance System")
        st.sidebar.markdown("---")

        # Stats with pending alert count
        try:
            stats = self.surveillance_system.get_system_stats()
            st.sidebar.metric("Users", stats["authorized_users"])
            st.sidebar.metric("Detections", stats["total_detections"])

            alerts_df = self.db.get_alert_logs()
            pending_count = 0
            if not alerts_df.empty and "Alert_Status" in alerts_df.columns:
                pending_count = (
                    alerts_df["Alert_Status"].str.upper() == "PENDING"
                ).sum()

            st.sidebar.metric("Active Alerts (Pending)", pending_count)
        except Exception as e:
            st.sidebar.warning(f"⚠️ Unable to load stats: {e}")

        st.sidebar.markdown("---")

        st.sidebar.subheader("⚡ Quick Actions")
        if st.sidebar.button("🔄 Retrain Model", use_container_width=True):
            self.retrain_model()
        if st.sidebar.button("📧 Email Setup", use_container_width=True):
            st.session_state.current_page = "email_setup"

        st.sidebar.markdown("---")
        st.sidebar.subheader("📱 Navigation")
        pages = {
            "🏠 Dashboard": "dashboard",
            "🎥 Surveillance": "surveillance",
            "👤 User Management": "users",
            "🚨 Active Alerts": "alerts",
        }
        for p_name, p_key in pages.items():
            if st.sidebar.button(p_name, use_container_width=True, key=f"nav_{p_key}"):
                st.session_state.current_page = p_key

    def retrain_model(self):
        try:
            if not self.surveillance_system:
                st.sidebar.error("⚠️ System not initialized.")
                return
            with st.spinner("🔄 Rebuilding embeddings..."):
                self.surveillance_system._load_embeddings()   # refresh in-place
                count = len(self.surveillance_system.embeddings)
                if count > 0:
                    st.sidebar.success(f"✅ Embeddings refreshed for {count} user(s).")
                else:
                    st.sidebar.warning("⚠️ No users found to embed. Register users first.")
        except Exception as e:
            st.sidebar.error(f"❌ Error: {e}")


    def dashboard_page(self):
        st.markdown(
            '<h1 class="main-header">🏠 Smart Home Surveillance Dashboard</h1>',
            unsafe_allow_html=True,
        )

        stats = self.surveillance_system.get_system_stats()
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("📊 Detections", stats["total_detections"])
        col2.metric("✅ Access Granted", stats["access_granted"])
        col3.metric("❌ Access Denied", stats["access_denied"])

        alerts_df = self.db.get_alert_logs()
        pending_count = (
            (alerts_df["Alert_Status"].str.upper() == "PENDING").sum()
            if not alerts_df.empty
            else 0
        )
        col4.metric("🚨 Active Alerts", pending_count)

        st.markdown("---")

        left, right = st.columns([2, 1])
        with left:
            st.subheader("📈 Recent Activity")
            logs = self.db.get_access_logs()
            if len(logs) > 0:
                for _, log in logs.tail(8).iterrows():
                    icon = "✅" if str(log["Status"]).upper() == "ACCESSED" else "❌"
                    st.write(f"{icon} {log['Name']} - {log['Time']} - {log['Status']}")
            else:
                st.info("No activity yet.")
        with right:
            st.subheader("🔔 Latest Alerts")
            alerts = self.db.get_alert_logs()
            if len(alerts) == 0:
                st.markdown('<div class="success-box">✅ No recent alerts</div>', unsafe_allow_html=True)
            else:
                for _, a in alerts.tail(3).iterrows():
                    status = str(a.get("Alert_Status", "PENDING")).upper()
                    if status == "REJECTED":
                        css = "rejected-box"
                    elif status.startswith("GRANTED"):
                        css = "granted-box"
                    else:
                        css = "alert-box"
                    st.markdown(
                        f"""
                        <div class="{css}">
                        👤 {a['Name']} • 🎭 {a.get('Mask_Status','Unknown')}<br/>
                        ⏰ {a['Time']}<br/>
                        Status: {status}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

    def alerts_page(self):
        """Active Alerts Page"""
        st.title("🚨 Active Alerts")

        alerts = self.db.get_alert_logs()
        if len(alerts) == 0:
            st.success("✅ No active alerts.")
            return

        if "Alert_Status" not in alerts.columns:
            alerts["Alert_Status"] = "PENDING"
        if "Image_Path" not in alerts.columns:
            alerts["Image_Path"] = ""

        alerts = alerts.tail(50).iloc[::-1]
        pending_count = (alerts["Alert_Status"].str.upper() == "PENDING").sum()
        st.subheader(f"📋 Pending Alerts: {pending_count}")

        for idx, a in alerts.iterrows():
            status = str(a.get("Alert_Status", "PENDING")).upper()
            if status == "REJECTED":
                box_class = "rejected-box"
            elif status.startswith("GRANTED"):
                box_class = "granted-box"
            else:
                box_class = "alert-box"

            chip_html = (
                '<span class="chip chip-danger">❌ Rejected</span>'
                if status == "REJECTED"
                else '<span class="chip chip-ok">🕒 Pending</span>'
                if status == "PENDING"
                else '<span class="chip">✅ Granted</span>'
            )

            st.markdown(
                f"""
                <div class="{box_class}">
                    <b>{a['Alert_Type']}</b> {chip_html}<br/>
                    👤 {a['Name']} • 🎭 {a.get('Mask_Status','Unknown')}<br/>
                    ⏰ {a['Time']} • 📍 {a.get('Location','-')}
                </div>
                """,
                unsafe_allow_html=True,
            )

            img_path = str(a.get("Image_Path", "")).strip()
            if img_path and os.path.exists(img_path):
                st.image(img_path, width=240, caption="Captured During Detection")

            # ACTION BUTTONS
            c1, c2, c3 = st.columns([1, 1.4, 1])
            with c1:
                if st.button("✅ Grant Permanent", key=f"perm_{idx}"):
                    self._update_alert_status(idx, alerts, "GRANTED_PERMANENT")
                    st.success("Permanent access granted.")
                    st.rerun()
            with c2:
                unit = st.selectbox(
                    "Unit", ["minutes", "hours", "days", "weeks", "years"], key=f"unit_{idx}"
                )
                val = st.number_input("Value", min_value=1, value=10, key=f"val_{idx}")
                if st.button("🕒 Grant Temporary", key=f"temp_{idx}"):
                    self.surveillance_system.grant_access(a["Name"], unit, val)
                    self._update_alert_status(idx, alerts, f"GRANTED_TEMPORARY_{val}_{unit}")
                    st.success(f"Granted temporary access for {val} {unit}.")
                    st.rerun()
            with c3:
                if st.button("❌ Reject", key=f"rej_{idx}"):
                    self._update_alert_status(idx, alerts, "REJECTED")
                    st.error(f"{a['Name']} marked as rejected.")
                    st.rerun()

            st.markdown("---")

    def _update_alert_status(self, idx, df, new_status):
        """Update only the clicked alert status (single row)."""
        try:
            csv_path = self.db.alert_log_file
            df_copy = df.copy()
            df_copy.loc[idx, "Alert_Status"] = new_status
            df_copy.iloc[::-1].to_csv(csv_path, index=False)
        except Exception as e:
            st.warning(f"⚠️ Could not update alert status: {e}")

    # ✅ Include your previous working versions here:
    def surveillance_page(self):
        """Surveillance view with camera and live detection."""
        st.title("🎥 Live Surveillance")

        st.session_state.camera_index = st.selectbox(
            "Select Camera", [0, 1, 2, 3], index=st.session_state.camera_index
        )

        cap = cv2.VideoCapture(st.session_state.camera_index)
        if not cap.isOpened():
            st.error("❌ Camera not accessible.")
            return

        c1, c2 = st.columns([3, 1])
        cam_placeholder = c1.empty()
        stat_placeholder = c2.empty()

        ctrl1, ctrl2, ctrl3 = st.columns(3)
        with ctrl1:
            if st.button("▶️ Start", type="primary"):
                st.session_state.surveillance_active = True
        with ctrl2:
            if st.button("⏸️ Stop"):
                st.session_state.surveillance_active = False
        with ctrl3:
            if st.button("📸 Capture Frame"):
                self.capture_frame()

        if st.session_state.surveillance_active:
            self.show_live_feed(cam_placeholder, stat_placeholder)
        else:
            self.show_static_feed(cam_placeholder, stat_placeholder)

    def show_live_feed(self, camera_placeholder, status_placeholder):
        cap = cv2.VideoCapture(st.session_state.camera_index)
        while st.session_state.surveillance_active:
            ret, frame = cap.read()
            if not ret:
                break
            try:
                processed = self.surveillance_system.process_frame(
                    frame, f"Cam_{st.session_state.camera_index}", st.session_state.admin_display
                )
            except:
                processed = frame
            camera_placeholder.image(processed, channels="BGR")
            status_placeholder.success("✅ Live feed running")
            time.sleep(0.1)
        cap.release()

    def show_static_feed(self, camera_placeholder, status_placeholder):
        cap = cv2.VideoCapture(st.session_state.camera_index)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret:
                cv2.putText(frame, "Surveillance Paused", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                camera_placeholder.image(frame, channels="BGR")
        cap.release()
        status_placeholder.info("⏸️ Surveillance stopped")

    def capture_frame(self):
        cap = cv2.VideoCapture(st.session_state.camera_index)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret:
                os.makedirs("captures", exist_ok=True)
                fname = f"capture_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                path = os.path.join("captures", fname)
                cv2.imwrite(path, frame)
                st.success(f"📸 Saved: {fname}")
                st.image(frame, channels="BGR")
        cap.release()

    def users_page(self):
        st.title("👤 User Management")
        tab1, tab2 = st.tabs(["📝 Register", "👥 Manage"])
        with tab1:
            self.register_user_tab()
        with tab2:
            self.manage_users_tab()

    def register_user_tab(self):
        st.subheader("📝 Register New User")
        with st.form("reg_form"):
            col1, col2 = st.columns(2)
            with col1:
                name = st.text_input("Full Name")
                relation = st.text_input("Relation")
                access = st.selectbox("Access Level", ["authorized", "guest", "restricted"])
                count = st.slider("Training Images", 5, 30, 15)
            with col2:
                st.markdown("✅ Use good lighting, multiple angles.")
            if st.form_submit_button("🚀 Start Registration"):
                if not name:
                    st.error("❌ Enter a name first.")
                else:
                    self.start_user_registration(name, relation, access, count)

    def start_user_registration(self, name, relation, access_level, num_images):
        try:
            from train_model import FaceTrainer
            trainer = FaceTrainer()
            with st.status("🎬 Capturing images..."):
                paths = trainer.capture_training_images(name, relation, num_images, access_level)
            if paths:
                # 🔄 immediately refresh FaceNet embeddings so user is recognized now
                self.surveillance_system._load_embeddings()
                st.success(f"✅ Registered {name} ({len(paths)} images)")
                st.balloons()
            else:
                st.error("❌ Capture failed")
        except Exception as e:
            st.error(f"❌ Error: {e}")

    def manage_users_tab(self):
        st.subheader("👥 Registered Users")
        try:
            users = self.db.get_registered_users()
            if not users:
                st.info("No users registered yet.")
                return
            for uid, info in users.items():
                display_name = f"👤 {info.get('name','Unknown')} – {info.get('relation','')}"
                with st.expander(display_name):
                    img_list = info.get("image_paths", [])
                    if img_list and os.path.exists(img_list[0]):
                        st.image(img_list[0], width=150)
                    st.write(f"Access: {info.get('access_level', 'authorized')}")
                    st.write(f"Images: {len(info.get('image_paths', []))}")
                    if st.button("🗑️ Delete", key=f"del_{uid}"):
                        if self.delete_user(uid):
                            st.success(f"Deleted {info.get('name','')}")
                            st.rerun()
        except Exception as e:
            st.error(f"❌ Load error: {e}")

    def delete_user(self, uid):
        try:
            users = self.db.get_registered_users()
            if uid not in users:
                return False

            info = users[uid]
            # Remove files on disk
            img_list = info.get("image_paths", []) or []
            for p in img_list:
                try:
                    if os.path.exists(p):
                        os.remove(p)
                except Exception:
                    pass
            # Attempt to remove now-empty parent folder
            if img_list:
                parent = os.path.dirname(img_list[0])
                try:
                    if os.path.isdir(parent) and len(os.listdir(parent)) == 0:
                        os.rmdir(parent)
                except Exception:
                    pass

            # Remove from JSON
            del users[uid]
            with open("data/registered_users.json", "w") as f:
                json.dump(users, f, indent=4)

            # 🔄 refresh embeddings so counts/recognition update instantly
            self.surveillance_system._load_embeddings()
            return True
        except Exception as e:
            st.error(f"❌ Delete failed: {e}")
            return False

    def email_setup_page(self):
        st.title("📧 Email Setup")
        st.info("Configure SMTP for intrusion alerts (with image attachments).")
        with st.form("email_cfg"):
            col1, col2 = st.columns(2)
            with col1:
                smtp = st.text_input("SMTP Server", "smtp.gmail.com")
                port = st.number_input("Port", 587)
                sender = st.text_input("Sender Email")
            with col2:
                pwd = st.text_input("App Password", type="password")
                admin = st.text_input("Admin Email")
                enabled = st.checkbox("Enable", True)
            if st.form_submit_button("💾 Save Config"):
                try:
                    self.email_notifier.configure_email(smtp, port, sender, pwd, admin)
                    st.session_state.email_configured = bool(enabled)
                    st.session_state.admin_display = admin.split("@")[0] if admin else "Admin"
                    st.success("✅ Email config saved")
                except Exception as e:
                    st.error(f"❌ {e}")

    def run(self):
        """Main router to switch between pages."""
        self.setup_page()
        self.sidebar()

        try:
            page = st.session_state.current_page
            if page == "dashboard":
                self.dashboard_page()
            elif page == "surveillance":
                self.surveillance_page()
            elif page == "users":
                self.users_page()
            elif page == "alerts":
                self.alerts_page()
            elif page == "email_setup":
                self.email_setup_page()
            else:
                self.dashboard_page()
        except Exception as e:
            st.error(f"🚨 Application Error: {e}")
            st.info("Please refresh and try again.")


if __name__ == "__main__":
    app = SurveillanceStreamlitApp()
    app.run()
