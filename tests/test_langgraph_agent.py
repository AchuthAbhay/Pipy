import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessageChunk, ToolMessage

from minipi.agent import Agent
from minipi.tools.filesystem import list_files
from minipi.tools.registry import execute_tool


class FakeModel:
    def __init__(self, response_batches):
        self.response_batches = iter(response_batches)

    def bind_tools(self, tools):
        self.tools = tools
        return self

    def stream(self, messages):
        yield from next(self.response_batches)


class LangGraphAgentTests(unittest.TestCase):
    @patch("minipi.tools.registry.list_files", return_value="[DIR] minipi")
    def test_graph_executes_registered_tool_and_returns_final_answer(
        self,
        mock_list_files,
    ):
        model = FakeModel(
            [
                [
                    AIMessageChunk(
                        content="",
                        tool_call_chunks=[
                            {
                                "name": "list_files",
                                "args": '{"path":"."}',
                                "id": "call-1",
                                "index": 0,
                            }
                        ],
                    )
                ],
                [AIMessageChunk(content="I found the minipi directory.")],
            ]
        )

        with patch("minipi.agent.create_chat_model", return_value=model):
            agent = Agent()
            result = agent.run("Inspect my project directory.")

        self.assertEqual(result, "I found the minipi directory.")
        mock_list_files.assert_called_once_with(".")
        tool_messages = [
            message for message in agent.messages if isinstance(message, ToolMessage)
        ]
        self.assertEqual(len(tool_messages), 1)
        self.assertEqual(tool_messages[0].tool_call_id, "call-1")
        self.assertEqual(tool_messages[0].content, "[DIR] minipi")

    def test_plain_json_content_is_not_executed(self):
        model = FakeModel(
            [
                [
                    AIMessageChunk(
                        content='{"name": "list_files", "arguments": {"path": "."}}'
                    )
                ]
            ]
        )

        with patch("minipi.agent.create_chat_model", return_value=model):
            with patch("minipi.tools.registry.list_files") as mock_list_files:
                agent = Agent()
                result = agent.run("Inspect the project directory.")

        self.assertIn('"name": "list_files"', result)
        mock_list_files.assert_not_called()

    def test_unknown_tool_returns_error(self):
        result = execute_tool("delete_everything", {"path": "."})
        self.assertIn("Unknown tool", result)

    def test_invalid_tool_arguments_return_error(self):
        result = execute_tool("list_files", {"unknown": "."})
        self.assertIn("Invalid arguments", result)

    def test_invalid_directory_path(self):
        result = list_files("../outside")
        self.assertIn("outside the workspace", result)

    def test_clear_resets_history(self):
        model = FakeModel([[AIMessageChunk(content="answer")]])
        with patch("minipi.agent.create_chat_model", return_value=model):
            agent = Agent()
            agent.run("Remember this.")
            agent.clear()
        self.assertEqual(agent.messages, [])

    def test_normal_question_without_tool_calls(self):
        model = FakeModel([[AIMessageChunk(content="This is a normal answer.")]])
        with patch("minipi.agent.create_chat_model", return_value=model):
            agent = Agent()
            self.assertEqual(agent.run("What is Python?"), "This is a normal answer.")

    def test_tokens_are_forwarded_to_callback(self):
        model = FakeModel(
            [
                [
                    AIMessageChunk(content="Streaming "),
                    AIMessageChunk(content="works."),
                ]
            ]
        )
        tokens = []
        with patch("minipi.agent.create_chat_model", return_value=model):
            agent = Agent()
            result = agent.run("What is Python?", on_token=tokens.append)

        self.assertEqual(result, "Streaming works.")
        self.assertEqual("".join(tokens), "Streaming works.")


if __name__ == "__main__":
    unittest.main()
