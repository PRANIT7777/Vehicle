"""
Email alert helper using smtplib.

This module sends an email with:
- Subject
- Plain-text body
- Attached evidence image (JPEG)
"""

import os
import smtplib
from email.mime.base import MIMEBase
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email import encoders


def send_email_alert(
    smtp_server: str,
    smtp_port: int,
    sender_email: str,
    sender_password: str,
    receiver_email: str,
    subject: str,
    body: str,
    image_path: str,
):
    """
    Send an email with an attached image.

    Uses an SSL connection (e.g., for Gmail: smtp.gmail.com:465).

    Args:
        smtp_server: SMTP server hostname.
        smtp_port: SMTP port (e.g., 465 for SSL).
        sender_email: Sender email address.
        sender_password: Sender email password or app password.
        receiver_email: Receiver email address.
        subject: Email subject.
        body: Plain text body.
        image_path: Path to image file to attach.
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Evidence image not found: {image_path}")

    # Create email message
    msg = MIMEMultipart()
    msg["From"] = sender_email
    msg["To"] = receiver_email
    msg["Subject"] = subject

    msg.attach(MIMEText(body, "plain"))

    # Attach image
    with open(image_path, "rb") as f:
        part = MIMEBase("application", "octet-stream")
        part.set_payload(f.read())

    encoders.encode_base64(part)
    part.add_header(
        "Content-Disposition",
        f'attachment; filename="{os.path.basename(image_path)}"',
    )
    msg.attach(part)

    # Send email over SSL
    with smtplib.SMTP_SSL(smtp_server, smtp_port) as server:
        server.login(sender_email, sender_password)
        server.send_message(msg)