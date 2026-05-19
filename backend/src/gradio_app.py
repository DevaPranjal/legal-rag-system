"""Legal RAG Gradio chat interface — clean, light-themed."""

import json
import logging
import os

import gradio as gr
import httpx

logger = logging.getLogger(__name__)

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")

# ---------------------------------------------------------------------------
# Theme & CSS
# ---------------------------------------------------------------------------

CUSTOM_THEME = gr.themes.Soft(
    primary_hue="blue",
    secondary_hue="gray",
    neutral_hue="gray",
    font=gr.themes.GoogleFont("Inter"),
).set(
    body_background_fill="#fafafa",
    block_background_fill="#ffffff",
    block_border_width="1px",
    block_border_color="#e5e7eb",
    block_radius="10px",
    button_primary_background_fill="#3b82f6",
    button_primary_background_fill_hover="#2563eb",
    button_primary_text_color="#ffffff",
    input_border_color="#d1d5db",
    input_border_color_focus="#3b82f6",
    input_background_fill="#ffffff",
)

CUSTOM_CSS = """
/* Container */
.gradio-container {
    max-width: 900px !important;
    margin: 0 auto !important;
}

/* Header */
.app-header { text-align: center; padding: 1.25rem 0 0.75rem; }
.app-header h1 { margin: 0; font-size: 1.6rem; font-weight: 700; color: #111827; }
.app-header p { margin: 0.25rem 0 0; font-size: 0.9rem; color: #6b7280; }

/* Disclaimer bar */
.disclaimer {
    background: #fffbeb; border: 1px solid #fde68a; border-radius: 8px;
    padding: 0.5rem 0.85rem; font-size: 0.8rem; color: #92400e;
    margin-bottom: 0.5rem;
}

/* Chat area */
.chat-window { border-radius: 10px !important; }

/* Example pills */
.example-pills { display: flex; flex-wrap: wrap; gap: 0.4rem; margin-bottom: 0.25rem; }
.example-pills button {
    font-size: 0.78rem !important; padding: 0.35rem 0.75rem !important;
    border-radius: 999px !important; background: #f3f4f6 !important;
    border: 1px solid #e5e7eb !important; color: #374151 !important;
    cursor: pointer !important; transition: background 0.15s !important;
}
.example-pills button:hover {
    background: #e5e7eb !important; border-color: #d1d5db !important;
}

/* Input row */
.input-row { gap: 0.5rem !important; }
.input-row .ask-btn { min-width: 80px !important; border-radius: 10px !important; }

/* Settings */
.settings-section { margin-top: 0.5rem; }

/* Responsive */
@media (max-width: 640px) {
    .app-header h1 { font-size: 1.3rem; }
    .example-pills button { font-size: 0.72rem !important; }
}
"""

# ---------------------------------------------------------------------------
# Example queries
# ---------------------------------------------------------------------------

EXAMPLES = [
    "What is the standard for summary judgment?",
    "Explain the doctrine of qualified immunity",
    "What are the elements of negligence?",
    "How does the Fourth Amendment apply to searches?",
]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _format_sources(sources: list) -> str:
    """Format source list into numbered markdown."""
    if not sources:
        return ""
    lines = ["\n\n---\n**Sources**\n"]
    for i, s in enumerate(sources, 1):
        title = s.get("title", "Unknown")
        url = s.get("source_url", "") or s.get("url", "")
        court = s.get("court", "")
        court_str = f" · {court}" if court else ""
        if url:
            lines.append(f"{i}. [{title}]({url}){court_str}")
        else:
            lines.append(f"{i}. {title}{court_str}")
    return "\n".join(lines)


def _format_reasoning(steps: list, in_scope: bool = True) -> str:
    """Format reasoning steps as a markdown details block."""
    if not steps:
        return ""
    body = "\n".join(f"  {i}. {s}" for i, s in enumerate(steps, 1))
    warning = "\n  ⚠️ Query was flagged as outside the legal domain." if not in_scope else ""
    return f"\n\n<details><summary>🔍 <b>Reasoning steps</b></summary>\n\n{body}{warning}\n\n</details>"


# ---------------------------------------------------------------------------
# Interface builder
# ---------------------------------------------------------------------------

def create_legal_rag_interface() -> gr.Blocks:
    """Create the Legal RAG Gradio interface."""

    with gr.Blocks(
        title="Legal Q&A",
    ) as demo:

        # ---- Header ----
        gr.HTML("""
        <div class="app-header">
            <h1>⚖️ Legal Q&A</h1>
            <p>Research assistant powered by court opinions</p>
        </div>
        """)

        # ---- Disclaimer ----
        gr.HTML("""
        <div class="disclaimer">
            ⚠️ <strong>Disclaimer:</strong> For research purposes only. Not legal advice. Consult a qualified attorney.
        </div>
        """)

        # ---- Chat window ----
        chatbot = gr.Chatbot(
            label="",
            height=480,
            elem_classes=["chat-window"],
            show_label=False,
            autoscroll=True,
        )

        # ---- Example pills ----
        with gr.Row(elem_classes=["example-pills"]):
            example_btns = []
            for q in EXAMPLES:
                short = q if len(q) <= 40 else q[:37] + "…"
                example_btns.append(gr.Button(short, size="sm"))

        # ---- Input row ----
        with gr.Row(elem_classes=["input-row"]):
            question_input = gr.Textbox(
                placeholder="Ask a legal question…",
                show_label=False,
                lines=1,
                max_lines=3,
                scale=5,
            )
            ask_btn = gr.Button("Ask", variant="primary", scale=1, elem_classes=["ask-btn"])
            clear_btn = gr.Button("✕", variant="secondary", scale=0, min_width=44)

        # ---- Settings (collapsed) ----
        with gr.Accordion("⚙️ Settings", open=False, elem_classes=["settings-section"]):
            with gr.Row():
                mode = gr.Radio(
                    choices=["Standard", "Agentic"],
                    value="Standard",
                    label="RAG Mode",
                    info="Agentic adds query validation & document grading",
                    scale=2,
                )
                model_dropdown = gr.Dropdown(
                    choices=["llama3.2:1b", "llama3.2:3b", "llama3.1:8b"],
                    value="llama3.2:1b",
                    label="Model",
                    scale=1,
                )
            with gr.Row():
                top_k_slider = gr.Slider(
                    minimum=3, maximum=10, value=5, step=1,
                    label="Documents to retrieve",
                    scale=2,
                )
                use_hybrid = gr.Checkbox(
                    value=True,
                    label="Hybrid search",
                    scale=1,
                )

        # ----------------------------------------------------------------
        # Event handlers
        # ----------------------------------------------------------------

        async def ask_question(question, history, mode_val, model_val, top_k_val, hybrid_val):
            """Send question to API and stream the response."""
            if not question or not question.strip():
                yield history, ""
                return

            history = history + [{"role": "user", "content": question}]

            try:
                async with httpx.AsyncClient(timeout=300) as client:

                    if mode_val == "Agentic":
                        # -- Agentic RAG (non-streaming) --
                        history = history + [{"role": "assistant", "content": "🔍 Analyzing your question…"}]
                        yield history, ""

                        resp = await client.post(
                            f"{API_BASE_URL}/api/v1/ask-agentic-legal",
                            json={"question": question, "model": model_val},
                        )
                        resp.raise_for_status()
                        data = resp.json()

                        answer = data.get("answer", "No answer available.")
                        answer += _format_sources(data.get("sources", []))
                        answer += _format_reasoning(
                            data.get("reasoning_steps", []),
                            data.get("is_in_scope", True),
                        )
                        answer += "\n\n*Not legal advice. For research only.*"

                        history[-1] = {"role": "assistant", "content": answer}
                        yield history, ""

                    else:
                        # -- Standard RAG (streaming) --
                        history = history + [{"role": "assistant", "content": ""}]
                        yield history, ""

                        accumulated = ""
                        sources = []

                        async with client.stream(
                            "POST",
                            f"{API_BASE_URL}/api/v1/stream-legal",
                            json={
                                "question": question,
                                "top_k": top_k_val,
                                "use_hybrid": hybrid_val,
                                "model": model_val,
                            },
                        ) as stream:
                            stream.raise_for_status()
                            async for line in stream.aiter_lines():
                                if not line.startswith("data: "):
                                    continue
                                try:
                                    event = json.loads(line[6:])
                                except json.JSONDecodeError:
                                    continue

                                etype = event.get("type", "")
                                if etype == "sources":
                                    sources = event.get("content", [])
                                elif etype == "token":
                                    accumulated += event.get("content", "")
                                    history[-1] = {"role": "assistant", "content": accumulated}
                                    yield history, ""
                                elif etype == "error":
                                    err_msg = event.get("content", "An error occurred.")
                                    accumulated += f"❌ {err_msg}\n\n"
                                    history[-1] = {"role": "assistant", "content": accumulated}
                                    yield history, ""
                                elif etype == "done":
                                    break

                        # Append sources & disclaimer after stream ends
                        accumulated += _format_sources(sources)
                        accumulated += "\n\n*Not legal advice. For research only.*"
                        history[-1] = {"role": "assistant", "content": accumulated}
                        yield history, ""

            except httpx.HTTPError as e:
                err = f"❌ Connection error: {e}\n\nPlease ensure the backend is running."
                if history and history[-1].get("role") == "assistant":
                    history[-1] = {"role": "assistant", "content": err}
                else:
                    history = history + [{"role": "assistant", "content": err}]
                yield history, ""
            except Exception as e:
                err = f"❌ Error: {e}"
                if history and history[-1].get("role") == "assistant":
                    history[-1] = {"role": "assistant", "content": err}
                else:
                    history = history + [{"role": "assistant", "content": err}]
                yield history, ""

        def clear_chat():
            return [], ""

        # ---- Wire events ----
        submit_inputs = [question_input, chatbot, mode, model_dropdown, top_k_slider, use_hybrid]
        submit_outputs = [chatbot, question_input]

        ask_btn.click(
            fn=ask_question,
            inputs=submit_inputs,
            outputs=submit_outputs,
        ).then(fn=lambda: "", outputs=[question_input])

        question_input.submit(
            fn=ask_question,
            inputs=submit_inputs,
            outputs=submit_outputs,
        ).then(fn=lambda: "", outputs=[question_input])

        clear_btn.click(fn=clear_chat, outputs=[chatbot, question_input])

        # Example pill buttons → populate input & auto-submit
        for btn, q in zip(example_btns, EXAMPLES):
            btn.click(
                fn=lambda query=q: query,
                outputs=[question_input],
            ).then(
                fn=ask_question,
                inputs=submit_inputs,
                outputs=submit_outputs,
            ).then(fn=lambda: "", outputs=[question_input])

    return demo


if __name__ == "__main__":
    demo = create_legal_rag_interface()
    demo.launch(server_name="0.0.0.0", server_port=7860, theme=CUSTOM_THEME, css=CUSTOM_CSS)
