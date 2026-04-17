from __future__ import annotations

import gradio as gr

from .workflow import LinkedInAgentWorkflow


APP_CSS = """
body {
    margin: 0;
    background: #0b1120;
    color: #e5edf7;
}

.gradio-container {
    background: #0b1120 !important;
}

.app-shell {
    min-height: 100vh;
    background: #0b1120;
    padding: 20px;
    box-sizing: border-box;
}

.layout {
    max-width: 1200px;
    margin: 0 auto;
    min-height: calc(100vh - 40px);
    display: flex;
    flex-direction: column;
    gap: 16px;
}

.header {
    color: #f8fbff;
}

.header h1 {
    margin: 0;
    font-size: 1.5rem;
    font-weight: 700;
}

.header p {
    margin: 6px 0 0;
    color: #94a3b8;
    font-size: 0.98rem;
}

.chat-panel {
    flex: 1;
    min-height: 0;
    border: 1px solid #1f2a44;
    border-radius: 16px;
    background: #111a2e;
    overflow: hidden;
}

.chat-wrap {
    height: 100%;
    padding: 12px;
    box-sizing: border-box;
}

.composer-panel {
    border: 1px solid #24324c;
    border-radius: 16px;
    background: #111a2e;
    padding: 12px;
}

.composer-row {
    align-items: center;
    gap: 12px;
}

#topic-box {
    flex: 1;
}

#topic-box > label,
#topic-box > div {
    border: 1px solid #33445f !important;
    border-radius: 12px !important;
    background: #1d2940 !important;
    box-shadow: none !important;
}

#topic-box textarea {
    min-height: 28px !important;
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    color: #e5edf7 !important;
    font-size: 1rem;
    resize: none !important;
}

#topic-box textarea::placeholder {
    color: #8ca0be !important;
}

#send-button button {
    width: 48px;
    min-width: 48px;
    height: 48px;
    border-radius: 12px;
    border: 1px solid #48617f;
    background: #425675;
    color: #ffffff;
    font-size: 1.1rem;
    box-shadow: none;
}

#send-button button:hover {
    background: #4b6284;
}

.chat-wrap .message-wrap {
    padding-top: 12px;
}

.chat-wrap .message {
    color: #e5edf7;
}

.chat-wrap .message.user .message-content {
    background: #2a374f;
    border: 1px solid #3c4c69;
    border-radius: 12px;
    color: #f8fbff;
}

.chat-wrap .message.bot .message-content {
    background: #162238;
    border: 1px solid #2c3a56;
    border-radius: 12px;
    color: #e5edf7;
}

.chat-wrap .message-content {
    box-shadow: none;
}

.chat-wrap .message-content img {
    margin-top: 14px;
    border-radius: 12px;
    border: 1px solid #2c3a56;
    max-width: 420px;
}

.chat-wrap button[aria-label="Copy"],
.chat-wrap button[aria-label="Share"],
.chat-wrap button[aria-label="Delete"] {
    display: none !important;
}

@media (max-width: 700px) {
    .app-shell {
        padding: 12px;
    }

    .layout {
        min-height: calc(100vh - 24px);
    }

    .header h1 {
        font-size: 1.25rem;
    }
}
"""


def get_theme() -> gr.Theme:
    return gr.themes.Base(
        primary_hue="blue",
        neutral_hue="slate",
    )


def create_app() -> gr.Blocks:
    workflow = LinkedInAgentWorkflow()

    async def handle_submit(topic: str, history: list[gr.ChatMessage] | None):
        history = list(history or [])
        cleaned_topic = topic.strip()
        if not cleaned_topic:
            yield history, ""
            return

        history.append(gr.ChatMessage(role="user", content=cleaned_topic))
        history.append(gr.ChatMessage(role="assistant", content="Generating content and image..."))
        yield history, ""

        try:
            result = await workflow.run(cleaned_topic)
        except Exception as exc:
            history[-1] = gr.ChatMessage(
                role="assistant",
                content=f"I could not complete the generation request.\n\nError: {exc}",
            )
            yield history, ""
            return

        history[-1] = gr.ChatMessage(
            role="assistant",
            content=[
                result.draft_post,
                gr.Image(value=result.image_output, show_label=False, container=False),
            ],
        )
        yield history, ""

    with gr.Blocks(title="LinkedIn Agent") as demo:
        with gr.Column(elem_classes=["app-shell"]):
            with gr.Column(elem_classes=["layout"]):
                gr.HTML(
                    """
                    <section class="header">
                        <h1>LinkedIn Agent</h1>
                        <p>Enter a topic to generate LinkedIn content and a matching image.</p>
                    </section>
                    """
                )

                with gr.Column(elem_classes=["chat-panel"]):
                    with gr.Column(elem_classes=["chat-wrap"]):
                        chatbot = gr.Chatbot(
                            value=[],
                            show_label=False,
                            height="100%",
                            buttons=[],
                            layout="bubble",
                            placeholder="Your LinkedIn post and generated image will appear here.",
                        )

                with gr.Column(elem_classes=["composer-panel"]):
                    with gr.Row(elem_classes=["composer-row"]):
                        topic_input = gr.Textbox(
                            elem_id="topic-box",
                            show_label=False,
                            placeholder="Type a topic...",
                            lines=1,
                            max_lines=6,
                            container=False,
                            autofocus=True,
                            scale=12,
                        )
                        send_button = gr.Button("➤", elem_id="send-button", scale=1)

            send_button.click(
                handle_submit,
                inputs=[topic_input, chatbot],
                outputs=[chatbot, topic_input],
                show_progress="hidden",
            )
            topic_input.submit(
                handle_submit,
                inputs=[topic_input, chatbot],
                outputs=[chatbot, topic_input],
                show_progress="hidden",
            )

    return demo
