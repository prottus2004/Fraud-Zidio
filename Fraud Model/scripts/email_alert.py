import smtplib
from email.mime.text import MIMEText

def send_alert(transaction_details, recipient_email, sender_email, sender_password):
    subject = "🚨 Fraudulent Transaction Detected!"
    body = f"Fraudulent Transaction Details:\n\n{transaction_details}"

    msg = MIMEText(body)
    msg['Subject'] = subject
    msg['From'] = sender_email
    msg['To'] = recipient_email

    try:
        # For Gmail, use smtp.gmail.com and port 587
        server = smtplib.SMTP("smtp.gmail.com", 587)
        server.starttls()
        server.login(sender_email, sender_password)
        server.sendmail(sender_email, recipient_email, msg.as_string())
        server.quit()
        print(f"✅ Email alert sent to {recipient_email}")
    except Exception as e:
        print(f"❌ Failed to send alert: {e}")
