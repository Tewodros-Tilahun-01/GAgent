"""Gradio chat UI with per-session LangGraph conversation memory."""

import json
from typing import Callable
from uuid import uuid4

import gradio as gr
from langchain_core.messages import AIMessage, ToolMessage

from agent import MAX_TOOL_CALLS, app

# ============================================================================
# UI CONFIGURATION CONSTANTS
# ============================================================================

# Content truncation settings
MAX_DISPLAY_CHARS = 2000
TRUNCATE_AT_CHARS = 1800

# Default verbosity (can be overridden by UI checkboxes)
DEFAULT_SHOW_TOOL_CALLS = True
DEFAULT_SHOW_TOOL_RESULTS = True


# ============================================================================
# TOOL RESULT FORMATTERS - Pluggable per tool name
# ============================================================================

def format_search_results(data: dict, tool_name: str) -> tuple[str, str]:
    """Format structured search results (title + URL only, no snippets)."""
    results = data.get("results", [])
    formatted_lines = []
    for idx, result in enumerate(results, start=1):
        if isinstance(result, dict):
            title = result.get("title", "")
            url = result.get("url", "")
            formatted_lines.append(f"{idx}. {title}")
            if url:
                formatted_lines.append(f"   {url}")
    
    content = "\n".join(formatted_lines) if formatted_lines else json.dumps(data, ensure_ascii=False, indent=2)
    icon = "🔍"
    return content, icon


def format_error(data: dict, tool_name: str) -> tuple[str, str]:
    """Format error messages."""
    content = f"Error: {data['error']}"
    icon = "⚠️"
    return content, icon


# Registry of tool-specific formatters
TOOL_FORMATTERS: dict[str, Callable[[dict, str], tuple[str, str]]] = {
    "web_search": format_search_results,
}


# ============================================================================
# TOOL DISPLAY FUNCTIONS
# ============================================================================

def add_tool_call_to_ui(visible_messages: list, tool_call: dict, show_calls: bool) -> None:
    """Add a tool call message to the UI (if enabled)."""
    if not show_calls:
        return
    
    tool_name = tool_call.get('name', 'tool')
    tool_args = tool_call.get('args', {})
    
    # Guard against non-JSON-serializable objects (datetimes, custom objects, etc.)
    try:
        args_json = json.dumps(tool_args, indent=2, default=str)
    except (TypeError, ValueError) as e:
        args_json = f"<Could not serialize arguments: {e}>\n{repr(tool_args)}"
    
    visible_messages.append(
        gr.ChatMessage(
            role="assistant",
            content=f"```json\n{args_json}\n```",
            metadata={"title": f"🔧 Used tool: {tool_name}"},
        )
    )


def add_tool_result_to_ui(visible_messages: list, chunk: ToolMessage, show_results: bool) -> None:
    """Add a tool result message to the UI (if enabled)."""
    if not show_results:
        return
    
    content = chunk.content
    if not isinstance(content, str):
        try:
            content = json.dumps(content, ensure_ascii=False, indent=2, default=str)
        except (TypeError, ValueError):
            content = repr(content)
    
    # Try to parse as JSON for structured display
    try:
        data = json.loads(content)
        
        # Handle error format (common to all tools)
        if isinstance(data, dict) and "error" in data:
            display_content, icon = format_error(data, chunk.name)
            visible_messages.append(
                gr.ChatMessage(
                    role="assistant",
                    content=display_content,
                    metadata={"title": f"{icon} {chunk.name}"},
                )
            )
            return
        
        # Check for tool-specific formatter
        if isinstance(data, dict) and "results" in data and chunk.name in TOOL_FORMATTERS:
            formatter = TOOL_FORMATTERS[chunk.name]
            display_content, icon = formatter(data, chunk.name)
            visible_messages.append(
                gr.ChatMessage(
                    role="assistant",
                    content=display_content,
                    metadata={"title": f"{icon} Results from {chunk.name}"},
                )
            )
            return
        
        # Generic structured data - show as formatted JSON
        else:
            content = json.dumps(data, ensure_ascii=False, indent=2, default=str)
    
    except (json.JSONDecodeError, ValueError):
        # Not JSON - treat as plain text
        pass
    
    # Truncate long content using constants
    if len(content) <= MAX_DISPLAY_CHARS:
        display_content = content
    else:
        truncated_chars = len(content) - TRUNCATE_AT_CHARS
        display_content = content[:TRUNCATE_AT_CHARS] + f"\n\n... [Truncated {truncated_chars} more characters]"
    
    # Display with code block for structured data
    visible_messages.append(
        gr.ChatMessage(
            role="assistant",
            content=f"```\n{display_content}\n```",
            metadata={"title": f"📤 Result from {chunk.name}"},
        )
    )


# ============================================================================
# CHAT FUNCTION
# ============================================================================

def chat_fn(message: str, history: list, session_id: str, show_calls: bool, show_results: bool):
    """Stream tool activity and the final answer for this browser session."""
    config = {
        "configurable": {"thread_id": session_id},
        "recursion_limit": MAX_TOOL_CALLS,
    }
    visible_messages: list[gr.ChatMessage] = [
        gr.ChatMessage(role="user", content=message)
    ]
    final_answer_index: int | None = None

    for chunk, _metadata in app.stream(
        {"messages": [("user", message)]},
        config=config,
        stream_mode="messages",
    ):
        # Handle tool calls
        if isinstance(chunk, AIMessage) and chunk.tool_calls:
            for tool_call in chunk.tool_calls:
                add_tool_call_to_ui(visible_messages, tool_call, show_calls)
            final_answer_index = None
        
        # Handle tool results
        elif isinstance(chunk, ToolMessage):
            add_tool_result_to_ui(visible_messages, chunk, show_results)
            final_answer_index = None
        
        # Handle AI response text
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

        # Yield after tool calls/results
        if isinstance(chunk, (AIMessage, ToolMessage)) and (
            (isinstance(chunk, AIMessage) and chunk.tool_calls) or isinstance(chunk, ToolMessage)
        ):
            yield list(visible_messages)


# ============================================================================
# GRADIO UI
# ============================================================================

with gr.Blocks(title="GAgent") as demo:
    session_state = gr.State(value=lambda: str(uuid4()))
    pending_message = gr.State("")
    
    gr.Markdown(
        """
        <div style="text-align: center;">
            <h1>🤖 GAgent</h1>
            <p>Research agent with web search, file analysis, and code execution.</p>
        </div>
        """
    )
    
    # Settings at the top (compact, collapsible)
    with gr.Accordion("⚙️ Settings", open=False):
        with gr.Row():
            show_calls_checkbox = gr.Checkbox(
                label="Show tool calls",
                value=DEFAULT_SHOW_TOOL_CALLS,
            )
            show_results_checkbox = gr.Checkbox(
                label="Show tool results",
                value=DEFAULT_SHOW_TOOL_RESULTS,
            )
    
    # Main chat interface
    chatbot = gr.Chatbot(label="Chat", height=450, elem_id="chat-history")

    with gr.Row(elem_id="input-row"):
        # Message input
        msg = gr.Textbox(
            placeholder="Write a message...",
            show_label=False,
            scale=10,
            container=False,
            lines=1,
            max_lines=4,
            elem_id="message-input",
        )
        
        # Send button
        submit_btn = gr.Button("Send", scale=0, min_width=80, variant="primary")
    
    # Chat handler wrapper
    def respond(message, history, session_id, show_calls, show_results):
        """Handle chat messages and stream responses."""
        if not message.strip():
            return history
        
        # Stream responses from the agent
        for new_messages in chat_fn(message, history, session_id, show_calls, show_results):
            yield new_messages

    def capture_and_clear(message):
        """Preserve the submitted text for processing and clear the input immediately."""
        return message, ""

    # Wire up the chat - submit button
    submit_btn.click(
        capture_and_clear,
        inputs=[msg],
        outputs=[pending_message, msg],
        queue=False,
    ).then(
        respond,
        inputs=[pending_message, chatbot, session_state, show_calls_checkbox, show_results_checkbox],
        outputs=[chatbot],
    )
    
    # Wire up the chat - enter key
    msg.submit(
        capture_and_clear,
        inputs=[msg],
        outputs=[pending_message, msg],
        queue=False,
    ).then(
        respond,
        inputs=[pending_message, chatbot, session_state, show_calls_checkbox, show_results_checkbox],
        outputs=[chatbot],
    )


if __name__ == "__main__":
    demo.launch(
        css="""
   
       


        """
    )
