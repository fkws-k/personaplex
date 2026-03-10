"""
PersonaPlex Web UI — Gradio interface powered by RunPod Flash.

Records or uploads audio from your microphone, sends it to the PersonaPlex
model running on a RunPod Flash GPU endpoint, and plays back the model's
spoken response with a live text transcript.

Usage:
    # Make sure flash_serve.py is deployed first:
    #   flash run flash_serve.py       (dev mode — local proxy to RunPod)
    #   flash deploy flash_serve.py    (production)

    # Then start the UI:
    pip install gradio
    python app.py

    # Opens at http://localhost:7860
"""

import asyncio
import base64
import os
import tempfile

import gradio as gr

# ---------------------------------------------------------------------------
# Import the Flash endpoint so calls are transparently routed to RunPod GPU
# ---------------------------------------------------------------------------
from flash_serve import infer, list_voices, VOICES, DEFAULT_VOICE, DEFAULT_PROMPT


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _run_async(coro):
    """Run an async coroutine from sync Gradio callbacks."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop and loop.is_running():
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor() as pool:
            return pool.submit(asyncio.run, coro).result()
    return asyncio.run(coro)


def process_audio(
    audio_path: str,
    voice: str,
    text_prompt: str,
    temp_audio: float,
    temp_text: float,
    topk_audio: int,
    topk_text: int,
    seed: int,
):
    """Send recorded audio to the Flash endpoint and return the response."""
    if audio_path is None:
        raise gr.Error("Please record or upload an audio clip first.")

    # Read the input WAV
    with open(audio_path, "rb") as f:
        audio_bytes = f.read()

    audio_b64 = base64.b64encode(audio_bytes).decode("ascii")

    result = _run_async(
        infer(
            {
                "audio_base64": audio_b64,
                "voice": voice,
                "text_prompt": text_prompt,
                "temp_audio": temp_audio,
                "temp_text": temp_text,
                "topk_audio": topk_audio,
                "topk_text": topk_text,
                "seed": seed,
            }
        )
    )

    if "error" in result:
        raise gr.Error(result["error"])

    # Decode response audio to a temp file for Gradio playback
    out_bytes = base64.b64decode(result["audio_base64"])
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp.write(out_bytes)
    tmp.close()

    transcript = result.get("text", "")
    return tmp.name, transcript


# ---------------------------------------------------------------------------
# Voice descriptions for the dropdown
# ---------------------------------------------------------------------------
VOICE_LABELS = {
    "NATF0.pt": "Natural Female 0",
    "NATF1.pt": "Natural Female 1",
    "NATF2.pt": "Natural Female 2",
    "NATF3.pt": "Natural Female 3",
    "NATM0.pt": "Natural Male 0",
    "NATM1.pt": "Natural Male 1",
    "NATM2.pt": "Natural Male 2",
    "NATM3.pt": "Natural Male 3",
    "VARF0.pt": "Varied Female 0",
    "VARF1.pt": "Varied Female 1",
    "VARF2.pt": "Varied Female 2",
    "VARF3.pt": "Varied Female 3",
    "VARF4.pt": "Varied Female 4",
    "VARM0.pt": "Varied Male 0",
    "VARM1.pt": "Varied Male 1",
    "VARM2.pt": "Varied Male 2",
    "VARM3.pt": "Varied Male 3",
    "VARM4.pt": "Varied Male 4",
}

EXAMPLE_PROMPTS = [
    "You are a wise and friendly teacher. Answer questions or provide advice in a clear and engaging way.",
    "You enjoy having a good conversation. Have a deep conversation about technology. Your name is Jane.",
    "You are a customer service representative for TechGadgets Inc. Your name is Alex. Be helpful and professional.",
    "You are an astronaut aboard the International Space Station, troubleshooting a malfunctioning CO2 scrubber while calmly explaining the process to mission control.",
]

# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------
with gr.Blocks(
    title="PersonaPlex",
    theme=gr.themes.Soft(),
) as demo:
    gr.Markdown(
        """
        # PersonaPlex
        ### Real-time persona-controllable speech-to-speech AI — powered by RunPod Flash
        Record or upload audio, pick a voice and persona, and hear the model respond.
        """
    )

    with gr.Row():
        # Left column — inputs
        with gr.Column(scale=1):
            audio_input = gr.Audio(
                label="Your audio",
                sources=["microphone", "upload"],
                type="filepath",
            )
            voice_dropdown = gr.Dropdown(
                choices=[(VOICE_LABELS.get(v, v), v) for v in VOICES],
                value=DEFAULT_VOICE,
                label="Voice",
            )
            text_prompt = gr.Textbox(
                label="Persona prompt",
                value=DEFAULT_PROMPT,
                lines=3,
            )
            gr.Examples(
                examples=[[p] for p in EXAMPLE_PROMPTS],
                inputs=[text_prompt],
                label="Example prompts",
            )

            with gr.Accordion("Sampling parameters", open=False):
                temp_audio = gr.Slider(0.0, 1.5, value=0.8, step=0.05, label="Audio temperature")
                temp_text = gr.Slider(0.0, 1.5, value=0.7, step=0.05, label="Text temperature")
                topk_audio = gr.Slider(1, 500, value=250, step=1, label="Audio top-k")
                topk_text = gr.Slider(1, 100, value=25, step=1, label="Text top-k")
                seed = gr.Number(value=-1, label="Seed (-1 = random)", precision=0)

            submit_btn = gr.Button("Generate response", variant="primary", size="lg")

        # Right column — outputs
        with gr.Column(scale=1):
            audio_output = gr.Audio(label="Model response", type="filepath")
            transcript_output = gr.Textbox(label="Transcript", lines=8)

    submit_btn.click(
        fn=process_audio,
        inputs=[
            audio_input,
            voice_dropdown,
            text_prompt,
            temp_audio,
            temp_text,
            topk_audio,
            topk_text,
            seed,
        ],
        outputs=[audio_output, transcript_output],
    )


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
