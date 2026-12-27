"""Gradio chat UI with per-session LangGraph conversation memory."""

import json
from uuid import uuid4

import gradio as gr
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.errors import GraphRecursionError
from agent import MAX_TOOL_CALLS, app

MAX_DISPLAY_CHARS = 2000
TRUNCATE_AT_CHARS = 1800
DEFAULT_SHOW_TOOL_CALLS = True
DEFAULT_SHOW_TOOL_RESULTS = True

# UI Constants
CHAT_HEIGHT = 450
MESSAGE_INPUT_SCALE = 10
SUBMIT_BUTTON_WIDTH = 80

def format_search_results(data: dict) -> str:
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
    return content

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
    
    title = f"📤 Result from {chunk.name}"
    try:
        data = json.loads(content)
        if isinstance(data, dict) and "error" in data:
            content, title = f"Error: {data['error']}", f"⚠️ {chunk.name}"
        elif isinstance(data, dict) and "results" in data and chunk.name == "web_search":
            content, title = format_search_results(data), f"🔍 Results from {chunk.name}"
        else:
            content = json.dumps(data, ensure_ascii=False, indent=2, default=str)
    except (json.JSONDecodeError, ValueError):
        pass

    if len(content) > MAX_DISPLAY_CHARS:
        removed = len(content) - TRUNCATE_AT_CHARS
        content = f"{content[:TRUNCATE_AT_CHARS]}\n\n... [Truncated {removed} more characters]"
    visible_messages.append(
        gr.ChatMessage(
            role="assistant",
            content=f"```\n{content}\n```",
            metadata={"title": title},
        )
    )


# ============================================================================
# CHAT FUNCTION
# ============================================================================

def _visible_history(history: list | None) -> list[gr.ChatMessage]:
    """Convert the Chatbot history into messages that can be extended while streaming."""
    visible_messages: list[gr.ChatMessage] = []

    for item in history or []:
        if isinstance(item, gr.ChatMessage):
            visible_messages.append(item)
            continue

        if isinstance(item, dict):
            role = item.get("role")
            content = item.get("content")
            if role in {"user", "assistant"} and content is not None:
                visible_messages.append(
                    gr.ChatMessage(
                        role=role,
                        content=content,
                        metadata=item.get("metadata"),
                    )
                )
            continue

        # Support the older Chatbot tuple format as well.
        if isinstance(item, (tuple, list)) and len(item) == 2:
            user_text, assistant_text = item
            if user_text:
                visible_messages.append(
                    gr.ChatMessage(role="user", content=user_text)
                )
            if assistant_text:
                visible_messages.append(
                    gr.ChatMessage(role="assistant", content=assistant_text)
                )

    return visible_messages


def chat_fn( message: str, history: list,  session_id: str,  show_calls: bool,  show_results: bool) -> gr.ChatMessage:
    """Stream tool activity and the final answer for this browser session."""
    config = {
        "configurable": {"thread_id": session_id},
        "recursion_limit": MAX_TOOL_CALLS,
    }
    # Keep the existing rendered transcript. Replacing it with only the current
    # turn causes previous messages to disappear after every submission.
    visible_messages = _visible_history(history)
    visible_messages.append(gr.ChatMessage(role="user", content=message))
    final_answer_index: int | None = None

    # Render the submitted message before waiting for the first model/tool
    # event, so the UI gives immediate feedback after Send or Enter is pressed.
    yield list(visible_messages)
    try:
        stream = app.stream(
            {"messages": [("user", message)]},
            config=config,
            stream_mode="messages",
        )
        for chunk, _metadata in stream:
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
    except GeneratorExit:
        # Handle graceful cancellation when user clicks Stop
        # Don't try to add any new messages; just return
        return
    except GraphRecursionError:
        visible_messages.append(
            gr.ChatMessage(
                role="assistant",
                content=(
                    "I could not complete this request because I reached the "
                    f"{MAX_TOOL_CALLS}-step tool limit."
                ),
            )
        )
        yield list(visible_messages)


# ============================================================================
# GRADIO UI
# ============================================================================

with gr.Blocks(title="GAgent") as demo:
    session_state = gr.State(value=lambda: str(uuid4()))
    pending_message = gr.State("")
    is_running = gr.State(False)
    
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
    chatbot = gr.Chatbot(label="Chat", height=CHAT_HEIGHT, elem_id="chat-history")
    clear_btn = gr.Button("Clear chat", size="sm")

    with gr.Row(elem_id="input-row"):
        # Message input
        msg = gr.Textbox(
            placeholder="Write a message...",
            show_label=False,
            scale=MESSAGE_INPUT_SCALE,
            container=False,
            lines=1,
            max_lines=4,
            elem_id="message-input",
        )
        
        # Send button
        submit_btn = gr.Button(
            "Send", 
            scale=0, 
            min_width=SUBMIT_BUTTON_WIDTH, 
            variant="primary", 
            elem_id="submit-button"
        )
    
    # Chat handler wrapper
    def respond(message, history, session_id, show_calls, show_results):
        """Handle chat messages and stream responses."""
        if not message.strip():
            yield history, gr.Button("Send", variant="primary"), False
            return
        yield history, gr.Button("Stop", variant="stop"), True
        for new_messages in chat_fn(message, history, session_id, show_calls, show_results):
            yield new_messages, gr.Button("Stop", variant="stop"), True
        yield new_messages, gr.Button("Send", variant="primary"), False

    def clear_and_save_message(message):
        """Save message to pending state and clear input."""
        return message, ""

    def set_running():
        """Update UI to show processing state."""
        return gr.Button("Stop", variant="stop"), True

    def set_idle():
        """Update UI to show idle state."""
        return gr.Button("Send", variant="primary"), False

    def clear_chat(session_id):
        """Clear the rendered transcript and delete its agent checkpoint state."""
        app.checkpointer.delete_thread(session_id)
        return [], str(uuid4())

    clear_btn.click(
        clear_chat,
        inputs=[session_state],
        outputs=[chatbot, session_state],
        queue=False,
    )

    def handle_submit(inputs):
        """Common handler for both button click and Enter key."""
        return (
            clear_and_save_message(inputs["msg"]),
            set_running(),
            respond(
                inputs["pending_message"],
                inputs["chatbot"],
                inputs["session_id"],
                inputs["show_calls"],
                inputs["show_results"],
            ),
        )

    # Wire up submit button
    submit_response = submit_btn.click(
        clear_and_save_message, 
        [msg], 
        [pending_message, msg], 
        queue=False
    ).then(
        set_running, 
        None, 
        [submit_btn, is_running], 
        queue=False
    ).then(
        respond,
        [pending_message, chatbot, session_state, show_calls_checkbox, show_results_checkbox],
        [chatbot, submit_btn, is_running],
    )
    
    # Wire up Enter key
    enter_response = msg.submit(
        clear_and_save_message, 
        [msg], 
        [pending_message, msg], 
        queue=False
    ).then(
        set_running, 
        None, 
        [submit_btn, is_running], 
        queue=False
    ).then(
        respond,
        [pending_message, chatbot, session_state, show_calls_checkbox, show_results_checkbox],
        [chatbot, submit_btn, is_running],
    )

    # Allow clicking the button again to cancel the active generation
    submit_btn.click(
        set_idle,
        None,
        [submit_btn, is_running],
        cancels=[submit_response, enter_response],
        queue=False,
        trigger_mode="multiple",
    )


if __name__ == "__main__":
    demo.launch(
        css="""
        #submit-button[data-variant="stop"]::before {
            content: "";
            display: inline-block;
            width: 0.8rem;
            height: 0.8rem;
            margin-right: 0.45rem;
            border: 2px solid currentColor;
            border-top-color: transparent;
            border-radius: 50%;
            animation: gagent-spin 0.8s linear infinite;
        }

        @keyframes gagent-spin {
            to { transform: rotate(360deg); }
        }


        """
    )
