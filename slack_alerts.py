"""
Lightweight Slack notifier used by the chest classifier training pipeline.

- Loads SLACK_BOT_TOKEN, SLACK_USER_ID_1, SLACK_USER_ID_2 from slack.env (or env).
- All sends are best-effort: never raises into the training loop on Slack failure.
- Use `notify(msg)` for plain text and `notify_metrics(...)` for structured updates.
"""
from __future__ import annotations

import logging
import os
import signal
import socket
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

# Resolve env file in a few sensible places without forcing layout.
_DEFAULT_ENV_CANDIDATES = [
    "slack.env",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "slack.env"),
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "slack.env"),
    "/home/ai-user/chest_classifier/slack.env",
]


def _load_env() -> None:
    try:
        from dotenv import load_dotenv
        for p in _DEFAULT_ENV_CANDIDATES:
            if p and os.path.isfile(p):
                load_dotenv(p, override=False)
                logger.debug(f"slack_alerts: loaded {p}")
                return
    except Exception as e:
        logger.debug(f"slack_alerts: dotenv unavailable ({e}); relying on os.environ")


_load_env()

_TOKEN: Optional[str] = os.environ.get("SLACK_BOT_TOKEN")
_USER_IDS: List[str] = [
    uid for uid in (os.environ.get("SLACK_USER_ID_1"), os.environ.get("SLACK_USER_ID_2")) if uid
]
_HOST: str = socket.gethostname()


def is_enabled() -> bool:
    return bool(_TOKEN and _USER_IDS)


def _build_mentions() -> str:
    return " ".join(f"<@{uid}>" for uid in _USER_IDS)


def notify(message: str, mention: bool = True) -> None:
    """Send `message` to every configured Slack user. Never raises."""
    if not is_enabled():
        logger.debug("slack_alerts: not configured; skipping.")
        return
    try:
        from slack_sdk import WebClient
        from slack_sdk.errors import SlackApiError
    except Exception as e:
        logger.warning(f"slack_alerts: slack_sdk not installed ({e}); skipping.")
        return

    client = WebClient(token=_TOKEN)
    prefix = f"[{_HOST}] "
    text = (f"{_build_mentions()}\n" if mention else "") + prefix + message
    for uid in _USER_IDS:
        try:
            client.chat_postMessage(channel=uid, text=text)
        except SlackApiError as e:
            logger.warning(f"slack_alerts: send failed for {uid}: {e.response.get('error')}")
        except Exception as e:  # network etc.
            logger.warning(f"slack_alerts: send failed for {uid}: {e}")


def notify_metrics(title: str, metrics: Dict[str, float], mention: bool = False) -> None:
    """Format and send a metrics dict (loss/accuracy/f1/...) as a single message."""
    pretty = "\n".join(
        f"  - {k}: {v:.4f}" if isinstance(v, (int, float)) else f"  - {k}: {v}"
        for k, v in metrics.items()
    )
    notify(f"*{title}*\n{pretty}", mention=mention)


def _signal_name(signum: int) -> str:
    try:
        return signal.Signals(signum).name
    except Exception:
        return "?"


def notify_training_process_exit(exit_code: int, context: str = "") -> None:
    """
    Notify when the training *process* exited abnormally. Intended for the shell wrapper:
    SIGKILL/OOM does not run Python exception handlers, but bash sees exit code 128+signal.

    Call only for exits that did not already send a Slack from Python (e.g. exit code >= 128).
    Normal failures that call slack_notify() and sys.exit(1) should not duplicate — wrapper skips code 1.
    """
    if exit_code == 0:
        return
    lines = [f":rotating_light: *Training process exited* — shell exit code `{exit_code}`"]
    if exit_code >= 128:
        sig = exit_code - 128
        lines.append(f"  • Likely signal *{_signal_name(sig)}* ({sig})")
        if sig == 9:
            lines.append("  • SIGKILL often means *Linux OOM killer* or `kill -9`.")
        elif sig == 15:
            lines.append("  • SIGTERM — scheduler, systemd, or `kill`.")
        elif sig == 2:
            lines.append("  • SIGINT — Ctrl+C.")
    elif exit_code < 0:
        lines.append(f"  • Negative code ({exit_code}) — unusual; check job runner.")
    ctx = ("\n" + context.strip()) if context.strip() else ""
    notify("\n".join(lines) + ctx, mention=True)
