# SPDX-License-Identifier: Apache-2.0
"""Pluggable mind: any OpenAI-compatible chat endpoint, including a local server."""

from halolive.mind.openai_compatible import MindError, chat_completions_url, complete_chat, iter_content_deltas

__all__ = ["MindError", "chat_completions_url", "complete_chat", "iter_content_deltas"]
