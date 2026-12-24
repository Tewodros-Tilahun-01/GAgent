"""Gradio chat UI with per-session LangGraph conversation memory."""

import json
from uuid import uuid4

import gradio as gr
from langchain_core.messages import AIMessage, ToolMessage

from agent import app


def chat_fn(message: str, history: list, session_id: str):
    """Stream tool activity and the final answer for this browser session."""
    config = {"configurable": {"thread_id": session_id}}
    visible_messages: list[gr.ChatMessage] = []
    final_answer_index: int | None = None

    for chunk, _metadata in app.stream(
        {"messages": [("user", message)]},
        config=config,
        stream_mode="messages",
    ):
        if isinstance(chunk, AIMessage) and chunk.tool_calls:
            for tool_call in chunk.tool_calls:
                visible_messages.append(
                    gr.ChatMessage(
                        role="assistant",
                        content=f"```json\n{json.dumps(tool_call.get('args', {}), indent=2)}\n```",
                        metadata={"title": f"🔧 Used tool: {tool_call.get('name', 'tool')}"},
                    )
                )
            final_answer_index = None
        elif isinstance(chunk, ToolMessage):
            content = chunk.content
            if not isinstance(content, str):
                content = json.dumps(content, ensure_ascii=False)
            truncated_content = content if len(content) <= 500 else content[:497] + "..."
            visible_messages.append(
                gr.ChatMessage(
                    role="assistant",
                    content=f"```\n{truncated_content}\n```",
                    metadata={"title": f"📤 Result from {chunk.name}"},
                )
            )
            final_answer_index = None
        elif isinstance(chunk, AIMessage) and chunk.content:
            content = chunk.content
            if not isinstance(content, str):
                content = "".join(
                    part.get("text", "") for part in content if isinstance(part, dict)
                )
            if not content:
                continue
            if final_answer_index is None:
                visible_messages.append(gr.ChatMessage(role="assistant", content=content))
                final_answer_index = len(visible_messages) - 1
            else:
                visible_messages[final_answer_index].content += content
            yield list(visible_messages)

        if isinstance(chunk, (AIMessage, ToolMessage)) and (
            (isinstance(chunk, AIMessage) and chunk.tool_calls) or isinstance(chunk, ToolMessage)
        ):
            yield list(visible_messages)


with gr.Blocks() as demo:
    session_state = gr.State(value=lambda: str(uuid4()))
    gr.ChatInterface(
        chat_fn,
        additional_inputs=[session_state],
        title="GAgent",
        description="Ask questions and see the agent's tool calls and results as it works.",
    )


if __name__ == "__main__":
    demo.launch()
