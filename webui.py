"""Gradio web UI for TeaBot.

Run:  python webui.py
Open: http://localhost:7860
"""

import gradio as gr

import teabot   # triggers Chroma + BM25 load on import


HEADER_HTML = """
<div class="teabot-header">
  <div class="teabot-title">TeaBot</div>
  <div class="teabot-sub">Your bilingual puerh &amp; yixing librarian &mdash; 1,084,452 indexed chunks across English and Chinese tea communities.</div>
</div>
"""

COMMANDS_MD = """
**Memory commands** (type as a message):

`remember: …` &nbsp;·&nbsp; `dislike: …` &nbsp;·&nbsp; `profile` &nbsp;·&nbsp; `reset`

`stash add: name | year | vendor | qty_g | notes`
`tasted: name | rating | notes`
`wishlist: name | max_price | notes`
`pot add: name | clay | volume_ml | for`
`forget <section> <n>` &nbsp;·&nbsp; `memory clear <section>`
"""


def chat_fn(message, history):
    """Gradio ChatInterface callback. Streams partial responses."""
    acc = ""
    for piece in teabot.answer(message):
        acc += piece
        yield acc


# Clean responsive CSS. Mobile is handled by Gradio's flex defaults + the
# media query at the bottom.
CSS = """
/* Load Noto Sans SC (Simplified Chinese) as a webfont fallback so CJK
   characters render even if the user's OS lacks a Chinese font. */
@import url('https://fonts.googleapis.com/css2?family=Noto+Sans+SC:wght@400;500;700&display=swap');

:root {
  /* Cap width so lines don't get unreadably wide on ultrawide monitors,
     but otherwise let the container fill the viewport. */
  --teabot-max: 1600px;
}

/* Container & layout */
.gradio-container {
  max-width: var(--teabot-max) !important;
  width: 100% !important;
  margin: 0 auto !important;
  padding: 8px 24px !important;
}

/* Make individual chat messages readable even when the container is wide. */
#teabot-chatbot .message,
#teabot-chatbot .message-row,
#teabot-chatbot .bubble {
  max-width: 1100px;
}

/* Header */
.teabot-header {
  padding: 14px 4px 10px 4px;
  border-bottom: 1px solid var(--border-color-primary, #e5e7eb);
  margin-bottom: 8px;
}
.teabot-title {
  font-size: 22px;
  font-weight: 600;
  letter-spacing: -0.01em;
}
.teabot-sub {
  font-size: 13px;
  opacity: 0.7;
  margin-top: 2px;
}

/* Chat sizing: fill viewport minus header + input + a little padding */
#teabot-chatbot {
  height: calc(100vh - 180px) !important;
  min-height: 500px;
  border-radius: 12px;
}

/* Examples row: chips look cleaner without icons */
.examples, .examples-table, .gradio-examples {
  gap: 6px !important;
}
.examples button, .gradio-examples button, .example {
  border-radius: 999px !important;
  font-size: 13px !important;
  padding: 6px 12px !important;
}

/* Kill every Gradio icon-glyph that depends on the icon font.
   These render as tofu boxes when the font fails to load. */
.gradio-container svg.feather,
.gradio-container .icon-button,
.gradio-container button .gr-button-icon,
.gradio-container .message-buttons-row,
.gradio-container .message-buttons,
.gradio-container button.copy-button,
.gradio-container .examples .icon,
.gradio-container .gradio-examples .icon,
.gradio-container .example-icon {
  display: none !important;
}
/* Some icons are emoji glyphs inside spans with class lucide / icon */
.gradio-container .lucide, .gradio-container .icon-wrap > svg {
  display: none !important;
}

/* Hide Gradio footer ("Use via API", "Built with Gradio") */
footer { display: none !important; }

/* Mobile tweaks */
@media (max-width: 640px) {
  .gradio-container { padding: 4px 6px !important; }
  .teabot-title { font-size: 19px; }
  .teabot-sub { font-size: 12px; }
  #teabot-chatbot { height: calc(100vh - 240px) !important; min-height: 360px; }
}
"""


with gr.Blocks(title="TeaBot", css=CSS, fill_height=True) as demo:
    gr.HTML(HEADER_HTML)

    chat_ui = gr.ChatInterface(
        fn=chat_fn,
        chatbot=gr.Chatbot(
            elem_id="teabot-chatbot",
            render_markdown=True,
            autoscroll=True,
            show_label=False,
        ),
        examples=[
            "best bang for the buck sheng puerh at least 20 years old",
            "compare Dayi 7542 vs Xiaguan 7663 taste",
            "is white2tea worth ordering from in 2025?",
            "what zhuni teapot should I get for sheng under 100ml?",
            "recommend aged sheng on taobao under 500 yuan",
            "profile",
        ],
        save_history=False,
        autoscroll=True,
        fill_height=True,
    )

    with gr.Accordion("Commands & memory", open=False):
        gr.Markdown(COMMANDS_MD)
        reset_btn = gr.Button("Reset chat history (profile kept)", size="sm")
        reset_status = gr.Markdown(visible=False)

    def _do_reset():
        teabot.reset_chat()
        return gr.Markdown(value="Chat history cleared.", visible=True)

    reset_btn.click(_do_reset, outputs=reset_status)


if __name__ == "__main__":
    # System fonts only — avoids downloading Google Fonts and any icon-font fallback.
    # CJK fallbacks added so Chinese tea names don't render as tofu boxes.
    theme = gr.themes.Soft(
        primary_hue="emerald",
        neutral_hue="slate",
        radius_size="md",
        font=["ui-sans-serif", "system-ui", "-apple-system", "Segoe UI",
              "Roboto", "Helvetica Neue", "Arial",
              "Noto Sans SC", "Microsoft YaHei", "PingFang SC",
              "Hiragino Sans GB", "Noto Sans CJK SC", "sans-serif"],
        font_mono=["ui-monospace", "SFMono-Regular", "Menlo", "Consolas", "monospace"],
    )
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        inbrowser=True,
        theme=theme,
    )
