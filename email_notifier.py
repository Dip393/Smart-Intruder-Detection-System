# email_notifier.py
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.image import MIMEImage
import json
import os
from datetime import datetime

class EmailNotifier:
    def __init__(self):
        self.config_file = "email_config.json"
        self.load_config()
    
    def load_config(self):
        """Load email configuration"""
        default_config = {
            "smtp_server": "smtp.gmail.com",
            "smtp_port": 587,
            "sender_email": "dbhattacharyya393@gmail.com",
            "sender_password": "jiqm ykxu nusa khah",
            "admin_email": "dbhattacharyya390@gmail.com",
            "enabled": False
        }
        
        if os.path.exists(self.config_file):
            try:
                with open(self.config_file, 'r') as f:
                    self.config = json.load(f)
            except:
                self.config = default_config
        else:
            self.config = default_config
            self.save_config()
    
    def save_config(self):
        """Save email configuration"""
        with open(self.config_file, 'w') as f:
            json.dump(self.config, f, indent=4)
    
    def configure_email(self, smtp_server, smtp_port, sender_email, sender_password, admin_email):
        """Configure email settings"""
        self.config.update({
            "smtp_server": smtp_server,
            "smtp_port": int(smtp_port),
            "sender_email": sender_email,
            "sender_password": sender_password,
            "admin_email": admin_email,
            "enabled": True
        })
        self.save_config()
        return True
    
    def send_alert(self, alert_type, person_name, confidence, location, additional_info=""):
        """Plain alert (text-only)"""
        if not self.config.get('enabled', False):
            print("ℹ️ Email notifications are disabled")
            return False
        
        try:
            subject = f"🚨 Security Alert: {alert_type}"
            body = f"""
Security Alert Notification

Alert Type: {alert_type}
Person: {person_name}
Confidence: {confidence:.1%}
Location: {location}
Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

Additional Information:
{additional_info}

Please check the surveillance system immediately.

--
Smart Home Surveillance System
            """
            msg = MIMEMultipart()
            msg['From'] = self.config['sender_email']
            msg['To'] = self.config['admin_email']
            msg['Subject'] = subject
            msg.attach(MIMEText(body, 'plain'))

            server = smtplib.SMTP(self.config['smtp_server'], self.config['smtp_port'])
            server.starttls()
            server.login(self.config['sender_email'], self.config['sender_password'])
            text = msg.as_string()
            server.sendmail(self.config['sender_email'], self.config['admin_email'], text)
            server.quit()
            print(f"✅ Email alert sent to {self.config['admin_email']}")
            return True
        except Exception as e:
            print(f"❌ Failed to send email: {e}")
            return False

    def send_alert_with_image(self, alert_type, person_name, confidence, location, mask_status, image_path):
        """Alert email with image attachment"""
        if not self.config.get('enabled', False):
            print("ℹ️ Email notifications are disabled")
            return False

        try:
            msg = MIMEMultipart()
            msg['From'] = self.config['sender_email']
            msg['To'] = self.config['admin_email']
            msg['Subject'] = f"🚨 Intruder Alert - {alert_type}"

            body = f"""
Security Alert

Type: {alert_type}
Person: {person_name}
Mask: {mask_status}
Confidence: {confidence*100:.1f}%
Location: {location}
Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

-- Smart Home Surveillance System
"""
            msg.attach(MIMEText(body, 'plain'))

            # Attach image if present
            if image_path and os.path.exists(image_path):
                with open(image_path, "rb") as f:
                    img = MIMEImage(f.read(), name=os.path.basename(image_path))
                    msg.attach(img)

            server = smtplib.SMTP(self.config['smtp_server'], self.config['smtp_port'])
            server.starttls()
            server.login(self.config['sender_email'], self.config['sender_password'])
            server.sendmail(self.config['sender_email'], self.config['admin_email'], msg.as_string())
            server.quit()
            print(f"✅ Email with image sent to {self.config['admin_email']}")
            return True
        except Exception as e:
            print(f"❌ Failed to send alert email: {e}")
            return False
    
    def send_access_granted_notification(self, person_name, access_type, duration=""):
        """Send notification when access is granted"""
        if not self.config.get('enabled', False):
            return False
        
        try:
            subject = f"✅ Access Granted: {person_name}"
            body = f"""
Access Granted Notification

Person: {person_name}
Access Type: {access_type}
{'Duration: ' + duration if duration else ''}
Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

This person has been granted access to the premises.

--
Smart Home Surveillance System
            """
            msg = MIMEMultipart()
            msg['From'] = self.config['sender_email']
            msg['To'] = self.config['admin_email']
            msg['Subject'] = subject
            msg.attach(MIMEText(body, 'plain'))

            server = smtplib.SMTP(self.config['smtp_server'], self.config['smtp_port'])
            server.starttls()
            server.login(self.config['sender_email'], self.config['sender_password'])
            text = msg.as_string()
            server.sendmail(self.config['sender_email'], self.config['admin_email'], text)
            server.quit()
            print(f"✅ Access notification sent for {person_name}")
            return True
        except Exception as e:
            print(f"❌ Failed to send access notification: {e}")
            return False
