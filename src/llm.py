"""LLM backend: call Claude via the claude CLI (uses subscription, not API key)."""

from __future__ import annotations

import logging
import os
import subprocess

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "opus"


def claude_call(
    system: str,
    user: str,
    model: str = DEFAULT_MODEL,
    max_tokens: int | None = None,
) -> str:
    """Call Claude via the claude CLI subprocess.

    Uses the user's Claude subscription (no API key needed).

    Args:
        system: System prompt text.
        user: User message text.
        model: Model alias ("opus", "sonnet", "haiku") or full name.
        max_tokens: Not directly supported by CLI — length is guided by prompt.

    Returns:
        Claude's response text.
    """
    args = [
        "claude",
        "-p",
        "--model", model,
        "--no-session-persistence",
    ]
    if system:
        args.extend(["--system-prompt", system])

    # Strip ANTHROPIC_API_KEY so claude CLI uses subscription, not API
    env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}

    logger.info(f"[claude-cli] Calling {model} (system: {len(system)} chars, user: {len(user)} chars)")

    result = subprocess.run(
        args,
        input=user,
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )

    if result.returncode != 0:
        stderr = result.stderr.strip()
        logger.error(f"[claude-cli] Error: {stderr}")
        raise RuntimeError(f"Claude CLI failed (exit {result.returncode}): {stderr}")

    text = result.stdout.strip()
    logger.info(f"[claude-cli] Response: {len(text)} chars")
    return text
