"""Hugging Face Spaces (Free Gradio SDK) entrypoint for UzhavanAIR 2.0.

Runs the full FastAPI + bilingual PWA application on port 7860 without Docker.
"""
import os

os.environ.setdefault("AIR_LOCAL_FILES_ONLY", "false")
os.environ.setdefault("AIR_LOW_MEMORY", "true")

import uvicorn
from app.main import app as fastapi_app

try:
    import gradio as gr

    try:
        import spaces
        gpu_decorator = spaces.GPU
    except ImportError:
        def gpu_decorator(fn=None, **_kwargs):
            return fn if fn is not None else (lambda f: f)

    @gpu_decorator
    def quick_health_ping(text: str) -> str:
        return f"Uzhavan AIR 2.0 active: {text}"

    with gr.Blocks(title="Uzhavan AIR 2.0") as info_ui:
        gr.Markdown(
            "# Uzhavan AIR 2.0 · உழவன் ஏர்\n"
            "The bilingual Tamil/English PWA interface is served at `/`.\n\n"
            "[Open Uzhavan AIR App](/)"
        )
        ping_in = gr.Textbox(value="ready", visible=False)
        ping_out = gr.Textbox(visible=False)
        ping_btn = gr.Button("Check", visible=False)
        ping_btn.click(fn=quick_health_ping, inputs=ping_in, outputs=ping_out)

    fastapi_app = gr.mount_gradio_app(fastapi_app, info_ui, path="/gradio")
except ImportError:
    pass

if __name__ == "__main__":
    port = int(os.getenv("GRADIO_SERVER_PORT", "7860"))
    print(f"Starting Uzhavan AIR 2.0 on 0.0.0.0:{port} (SPACE_ID={os.getenv('SPACE_ID', '')})", flush=True)
    uvicorn.run(fastapi_app, host="0.0.0.0", port=port)
