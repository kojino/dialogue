"""Slack bot: Taniguchi x Hirai dialogue in Slack threads.

One app posts as three identities using chat:write.customize:
  - 谷口忠大 (with photo)
  - 平井靖史 (with avatar)
  - Structural Summary (default bot icon)

Setup:
  1. Create a Slack app at api.slack.com/apps
  2. Enable Socket Mode → generate App-Level Token (connections:write)
  3. Bot Token Scopes: chat:write, chat:write.customize, app_mentions:read
  4. Subscribe to bot events: app_mention
  5. Install to workspace
  6. Set in .env:
     SLACK_BOT_TOKEN=xoxb-...
     SLACK_APP_TOKEN=xapp-...
     TANIGUCHI_ICON_URL=https://...  (upload image and paste public URL)
     HIRAI_ICON_URL=https://...      (upload image and paste public URL)
"""

from __future__ import annotations

import logging
import os
import threading

from dotenv import load_dotenv
from slack_bolt import App
from slack_bolt.adapter.socket_mode import SocketModeHandler

from src.orchestrator import Orchestrator

load_dotenv(override=True)
logger = logging.getLogger(__name__)

SLACK_BOT_TOKEN = os.environ.get("SLACK_BOT_TOKEN", "")
SLACK_APP_TOKEN = os.environ.get("SLACK_APP_TOKEN", "")

# Icon URLs for each researcher
TANIGUCHI_ICON_URL = os.environ.get(
    "TANIGUCHI_ICON_URL",
    "https://www.dropbox.com/scl/fi/8m1o0xgyspnuzzr017fam/tanichu.jpg?rlkey=pn4ctrwuavek8jp1ggpg9cvao&st=r2fav4xb&raw=1",
)
HIRAI_ICON_URL = os.environ.get(
    "HIRAI_ICON_URL",
    "https://ca.slack-edge.com/T0AEQGDELSG-U0AL2BNC84Q-3fef70ee10ed-512",
)

PERSONA_CONFIG = {
    "taniguchi": {
        "username": "谷口bot",
        "icon_url": TANIGUCHI_ICON_URL,
    },
    "hirai": {
        "username": "平井bot",
        "icon_url": HIRAI_ICON_URL,
    },
    "summary": {
        "username": "Structural Summary",
        "icon_url": "",
    },
}

app = App(token=SLACK_BOT_TOKEN)


def _md_to_slack(text: str) -> str:
    """Convert Markdown to Slack mrkdwn format."""
    import re
    # **bold** → *bold*
    text = re.sub(r'\*\*(.+?)\*\*', r'*\1*', text)
    # _italic_ is the same in Slack, but *italic* (single) → _italic_
    # Only convert single * that aren't already bold (i.e., not preceded/followed by *)
    text = re.sub(r'(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)', r'_\1_', text)
    # ### heading / ## heading / # heading → *heading* (bold)
    text = re.sub(r'^#{1,3}\s+(.+)$', r'*\1*', text, flags=re.MULTILINE)
    return text


def _post_to_slack(client, channel: str, thread_ts: str, author: str, text: str):
    """Post a dialogue turn to Slack with the appropriate persona."""
    config = PERSONA_CONFIG.get(author, {})

    if author == "question":
        # Question is already visible as the user's message; skip
        return

    text = _md_to_slack(text)

    kwargs = {
        "channel": channel,
        "thread_ts": thread_ts,
        "text": text,
    }

    username = config.get("username")
    if username:
        kwargs["username"] = username

    icon_url = config.get("icon_url")
    if icon_url:
        kwargs["icon_url"] = icon_url

    client.chat_postMessage(**kwargs)


def _run_dialogue(client, channel: str, thread_ts: str, question: str):
    """Run the dialogue in a background thread and post results to Slack."""
    try:
        def on_output(author: str, text: str):
            _post_to_slack(client, channel, thread_ts, author, text)

        orchestrator = Orchestrator(on_output=on_output)
        orchestrator.run(question)

    except Exception as e:
        logger.exception("Dialogue failed")
        client.chat_postMessage(
            channel=channel,
            thread_ts=thread_ts,
            text=f"Error: {e}",
        )


@app.event("app_mention")
def handle_mention(event, client, say):
    """Handle @bot mentions — start a dialogue on the question."""
    text = event.get("text", "")
    channel = event["channel"]
    thread_ts = event.get("thread_ts") or event["ts"]

    # Strip the bot mention to get the question
    # Mentions look like: <@U12345> question text
    question = text.split(">", 1)[-1].strip() if ">" in text else text.strip()

    if not question:
        say(text="質問を入力してください。例: `@bot 意識とは何か？`", thread_ts=thread_ts)
        return

    # Acknowledge
    say(text=f"対話を開始します: _{question}_", thread_ts=thread_ts)

    # Run dialogue in background thread so we don't block Slack's 3s timeout
    t = threading.Thread(
        target=_run_dialogue,
        args=(client, channel, thread_ts, question),
        daemon=True,
    )
    t.start()


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )

    if not SLACK_BOT_TOKEN or not SLACK_APP_TOKEN:
        print("Error: SLACK_BOT_TOKEN and SLACK_APP_TOKEN must be set in .env")
        print("See src/slack_bot.py docstring for setup instructions.")
        return

    handler = SocketModeHandler(app, SLACK_APP_TOKEN)
    print("Slack bot running (Socket Mode). Ctrl+C to stop.")
    handler.start()


if __name__ == "__main__":
    main()
