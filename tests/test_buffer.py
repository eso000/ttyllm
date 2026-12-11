"""Tests for the chat buffer: message handling and imported data."""

import unittest
from typing import Any

from ttyllm.buffer import Buffer

DEFAULT_MODEL = "llama3.2"


class TestSetData(unittest.TestCase):
    """Tests for set data."""

    def _import(self, chat: dict[str, Any]) -> Buffer:
        """Test helper: import."""
        buffer = Buffer()
        buffer.set_data({"chat": chat})
        return buffer

    def test_valid_chat_is_loaded(self) -> None:
        """Valid chat is loaded."""
        buffer = self._import(
            {
                "model": "m",
                "messages": [
                    {"role": "system", "content": "s"},
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "hello"},
                ],
            }
        )
        self.assertEqual(buffer.chat_data["model"], "m")
        self.assertEqual(len(buffer.chat_data["messages"]), 3)

    def test_tool_calls_message_is_loaded(self) -> None:
        # regression: an assistant message carrying both content and
        # tool_calls used to be rejected, so exported chats would not import
        """Tool calls message is loaded."""
        buffer = self._import(
            {
                "model": "m",
                "messages": [
                    {"role": "user", "content": "hi"},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "1",
                                "function": {"name": "x", "arguments": "{}"},
                            }
                        ],
                    },
                    {"role": "tool", "id": "1", "content": "done"},
                ],
            }
        )
        self.assertEqual(buffer.chat_data["model"], "m")
        self.assertEqual(len(buffer.chat_data["messages"]), 3)

    def test_tool_calls_only_message_is_loaded(self) -> None:
        """Tool calls only message is loaded."""
        buffer = self._import(
            {
                "model": "m",
                "messages": [
                    {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "id": "1",
                                "function": {"name": "x", "arguments": "{}"},
                            }
                        ],
                    }
                ],
            }
        )
        self.assertEqual(len(buffer.chat_data["messages"]), 1)

    def test_message_without_content_is_rejected(self) -> None:
        """Message without content is rejected."""
        buffer = self._import({"model": "m", "messages": [{"role": "user"}]})
        self.assertEqual(buffer.chat_data["model"], DEFAULT_MODEL)

    def test_bad_content_type_is_rejected(self) -> None:
        """Bad content type is rejected."""
        buffer = self._import(
            {"model": "m", "messages": [{"role": "user", "content": 5}]}
        )
        self.assertEqual(buffer.chat_data["model"], DEFAULT_MODEL)

    def test_missing_role_is_rejected(self) -> None:
        """Missing role is rejected."""
        buffer = self._import({"model": "m", "messages": [{"content": "hi"}]})
        self.assertEqual(buffer.chat_data["model"], DEFAULT_MODEL)

    def test_non_chat_payload_keeps_background_data(self) -> None:
        # no "chat" key: the payload itself is treated as the chat
        """Non chat payload keeps background data."""
        buffer = self._import(
            {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
        )
        self.assertEqual(buffer.chat_data["model"], "m")

    def test_partial_import_gains_defaults(self) -> None:
        """Partial import gains the stream and think defaults."""
        buffer = self._import(
            {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
        )
        self.assertTrue(buffer.chat_data["stream"])
        self.assertFalse(buffer.chat_data["think"])
        self.assertIn("model", buffer.openai_data)
        self.assertEqual(len(buffer.openai_data["messages"]), 1)

    def test_rejected_import_leaves_visuals_untouched(self) -> None:
        """Rejected import leaves the visual settings untouched."""
        buffer = Buffer()
        buffer.ai_name = "Keeper"
        buffer.set_data(
            {
                "visual": {"ai_name": "Changed"},
                "chat": {"model": "m", "messages": "not a list"},
            }
        )
        self.assertEqual(buffer.ai_name, "Keeper")

    def test_non_dict_payload_is_ignored(self) -> None:
        """Non dict chat payload is ignored."""
        buffer = Buffer()
        buffer.set_data({"chat": ["not", "a", "dict"]})  # type: ignore[dict-item]
        self.assertEqual(buffer.chat_data["model"], DEFAULT_MODEL)

    def test_non_dict_message_is_rejected(self) -> None:
        """Non dict message is rejected."""
        buffer = self._import(
            {"model": "m", "messages": ["not a dict"]}  # type: ignore[list-item]
        )
        self.assertEqual(buffer.chat_data["model"], DEFAULT_MODEL)

    def test_import_resets_pending_calls(self) -> None:
        """Import resets the pending tool calls."""
        buffer = Buffer()
        buffer.set_pending([{"approved": None}])
        buffer.set_data(
            {"chat": {"model": "m", "messages": [{"role": "user", "content": "hi"}]}}
        )
        self.assertFalse(buffer.has_pending)


class TestSnapshots(unittest.TestCase):
    """Tests for the locked snapshot accessors."""

    def test_options_is_a_copy(self) -> None:
        """Options returns an independent copy."""
        buffer = Buffer()
        options = buffer.options
        options["top_k"] = 999
        self.assertNotEqual(buffer.options["top_k"], 999)

    def test_visual_snapshot_is_a_copy(self) -> None:
        """Visual snapshot returns an independent copy."""
        buffer = Buffer()
        snapshot = buffer.visual_snapshot()
        snapshot["ai_name"] = "changed"
        self.assertEqual(buffer.ai_name, "AI")

    def test_status_snapshot_reports_state(self) -> None:
        """Status snapshot reports model, tokens and request flags."""
        buffer = Buffer()
        buffer.tokens = 42
        buffer.in_request = True
        snapshot = buffer.status_snapshot()
        self.assertEqual(snapshot["model"], buffer.chat_data["model"])
        self.assertEqual(snapshot["tokens"], 42)
        self.assertTrue(snapshot["in_request"])
        self.assertFalse(snapshot["queued"])
        self.assertFalse(snapshot["awaiting_approval"])


if __name__ == "__main__":
    unittest.main()
