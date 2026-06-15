"""Start an outbound Twilio call to a verified destination number.

This script is for the feedback-call workflow where Twilio should call the user.

Required environment variables:
    TWILIO_ACCOUNT_SID   (AC...)
    TWILIO_AUTH_TOKEN
    TWILIO_FROM_NUMBER   (your Twilio number, E.164 format)
    TWILIO_TO_NUMBER     (verified destination number, E.164 format)
    TWILIO_VOICE_URL     (public TwiML/webhook URL, e.g. https://<ngrok>/twilio/voice)

Usage:
    python twilio_outbound_call.py
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from base64 import b64encode


def required_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if value:
        return value
    raise ValueError(f"Missing required environment variable: {name}")


def build_auth_header(account_sid: str, auth_token: str) -> str:
    raw = f"{account_sid}:{auth_token}".encode("utf-8")
    return "Basic " + b64encode(raw).decode("ascii")


def create_outbound_call(
    account_sid: str,
    auth_token: str,
    from_number: str,
    to_number: str,
    voice_url: str,
) -> dict:
    endpoint = f"https://api.twilio.com/2010-04-01/Accounts/{account_sid}/Calls.json"
    payload = {
        "From": from_number,
        "To": to_number,
        "Url": voice_url,
        "Method": "POST",
    }

    data = urllib.parse.urlencode(payload).encode("utf-8")
    request = urllib.request.Request(endpoint, data=data, method="POST")
    request.add_header("Authorization", build_auth_header(account_sid, auth_token))
    request.add_header("Content-Type", "application/x-www-form-urlencoded")

    with urllib.request.urlopen(request, timeout=30) as response:
        body = response.read().decode("utf-8")
        return json.loads(body)


def main() -> int:
    try:
        account_sid = required_env("TWILIO_ACCOUNT_SID")
        auth_token = required_env("TWILIO_AUTH_TOKEN")
        from_number = required_env("TWILIO_FROM_NUMBER")
        to_number = required_env("TWILIO_TO_NUMBER")
        voice_url = required_env("TWILIO_VOICE_URL")
    except ValueError as exc:
        print(str(exc))
        return 1

    try:
        call = create_outbound_call(
            account_sid=account_sid,
            auth_token=auth_token,
            from_number=from_number,
            to_number=to_number,
            voice_url=voice_url,
        )
    except urllib.error.HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="replace")
        print(f"Twilio API HTTP error: {exc.code}")
        print(error_body)
        return 2
    except urllib.error.URLError as exc:
        print(f"Network error while calling Twilio API: {exc}")
        return 3

    print("Outbound call request accepted by Twilio.")
    print(f"Call SID: {call.get('sid', 'unknown')}")
    print(f"Status: {call.get('status', 'unknown')}")
    print(f"From: {call.get('from', from_number)}")
    print(f"To: {call.get('to', to_number)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
