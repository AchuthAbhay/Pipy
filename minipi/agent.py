from collections.abc import Callable

from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    HumanMessage,
    message_chunk_to_message,
)
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from minipi.config import MAX_TOOL_ROUNDS
from minipi.llm import create_chat_model
from minipi.tools.registry import LANGCHAIN_TOOLS


class Agent:
    def __init__(self):
        self.model = create_chat_model().bind_tools(LANGCHAIN_TOOLS)
        self.messages = []
        self.graph = self._create_graph()

    def _create_graph(self):
        graph = StateGraph(MessagesState)

        def call_model(state: MessagesState):
            response = None
            for chunk in self.model.stream(state["messages"]):
                if isinstance(chunk, AIMessageChunk):
                    response = chunk if response is None else response + chunk
                else:
                    response = chunk

            if response is None:
                raise RuntimeError("The chat model returned no response chunks.")

            if isinstance(response, AIMessageChunk):
                response = message_chunk_to_message(response)
            return {"messages": [response]}

        graph.add_node("agent", call_model)
        graph.add_node("tools", ToolNode(LANGCHAIN_TOOLS))
        graph.add_edge(START, "agent")
        graph.add_conditional_edges(
            "agent",
            tools_condition,
            {"tools": "tools", END: END},
        )
        graph.add_edge("tools", "agent")
        return graph.compile()

    def clear(self):
        """Reset conversation history."""
        self.messages = []

    def run(
        self,
        user_input: str,
        on_token: Callable[[str], None] | None = None,
    ) -> str:
        """Run one user turn and optionally forward response tokens."""
        final_state = None
        try:
            for mode, chunk in self.graph.stream(
                {"messages": [*self.messages, HumanMessage(content=user_input)]},
                config={"recursion_limit": (MAX_TOOL_ROUNDS * 2) + 1},
                stream_mode=["messages", "values"],
            ):
                if mode == "values":
                    final_state = chunk
                elif mode == "messages" and on_token is not None:
                    message_chunk, metadata = chunk
                    if metadata.get("langgraph_node") == "agent":
                        content = message_chunk.content
                        if isinstance(content, str) and content:
                            on_token(content)
                        elif isinstance(content, list):
                            for part in content:
                                if isinstance(part, dict) and part.get("type") == "text":
                                    on_token(part.get("text", ""))
        except GraphRecursionError:
            return (
                "Maximum tool execution rounds reached. "
                "Please give the agent a more specific task."
            )

        if final_state is None:
            raise RuntimeError("The agent graph completed without returning state.")

        self.messages = final_state["messages"]
        final_message = self.messages[-1]
        if isinstance(final_message, AIMessage):
            content = final_message.content
            if isinstance(content, str):
                return content
            return "\n".join(
                part.get("text", "") if isinstance(part, dict) else str(part)
                for part in content
            )

        return str(final_message.content)
