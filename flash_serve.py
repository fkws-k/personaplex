"""
PersonaPlex on RunPod Flash — serverless GPU inference endpoint.

This script defines a RunPod Flash endpoint that loads the PersonaPlex 7B
speech-to-speech model and runs turn-based inference: you send in audio (WAV)
and a persona configuration, and get back the model's spoken response as audio
plus a text transcript.

Usage:
    # First time setup
    pip install tetra-rp
    flash login

    # Deploy and run (from repo root)
    flash run flash_serve.py

    # Or deploy to production
    flash deploy flash_serve.py
"""

import os
import sys

# Ensure the moshi package is importable from the repo structure.
# Flash packages the project directory, so this path resolves on the worker too.
_moshi_pkg_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "moshi")
if _moshi_pkg_dir not in sys.path:
    sys.path.insert(0, _moshi_pkg_dir)

from runpod_flash import Endpoint, NetworkVolume, GpuGroup

# ---------------------------------------------------------------------------
# RunPod Flash configuration
# ---------------------------------------------------------------------------
volume = NetworkVolume(name="personaplex-cache", size=50)  # 50 GB for HF cache

api = Endpoint(
    name="personaplex",
    gpu=GpuGroup.ADA_24,  # RTX 4090 / L4 — 24 GB VRAM, enough for 7B bf16
    workers=(0, 1),
    idle_timeout=300,
    volume=volume,
    dependencies=[
        "torch>=2.2.0,<2.5",
        "numpy>=1.26,<2.2",
        "safetensors>=0.4.0,<0.5",
        "huggingface-hub>=0.24,<0.25",
        "einops==0.7",
        "sentencepiece==0.2",
        "sphn>=0.1.4,<0.2",
        "aiohttp>=3.10.5,<3.11",
    ],
    system_dependencies=["libopus-dev"],
    env={
        "HF_HOME": "/runpod-volume/huggingface",
        "NO_TORCH_COMPILE": "1",
    },
)


# ---------------------------------------------------------------------------
# Persistent model state (lives across requests on the same worker)
# ---------------------------------------------------------------------------
_state: dict = {}

VOICES = [
    "NATF0.pt", "NATF1.pt", "NATF2.pt", "NATF3.pt",
    "NATM0.pt", "NATM1.pt", "NATM2.pt", "NATM3.pt",
    "VARF0.pt", "VARF1.pt", "VARF2.pt", "VARF3.pt", "VARF4.pt",
    "VARM0.pt", "VARM1.pt", "VARM2.pt", "VARM3.pt", "VARM4.pt",
]

DEFAULT_VOICE = "NATF2.pt"
DEFAULT_PROMPT = (
    "You are a wise and friendly teacher. "
    "Answer questions or provide advice in a clear and engaging way."
)


def _ensure_models_loaded():
    """Lazily load all models on first request and cache them in _state."""
    if "ready" in _state:
        return

    import torch
    import sentencepiece
    from huggingface_hub import hf_hub_download
    from moshi.models import loaders
    from moshi.models.lm import LMGen

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hf_repo = loaders.DEFAULT_REPO

    # Download config.json (increments HF download counter)
    hf_hub_download(hf_repo, "config.json")

    # Mimi codec (two copies, matching server.py)
    mimi_weight = hf_hub_download(hf_repo, loaders.MIMI_NAME)
    mimi = loaders.get_mimi(mimi_weight, device)
    other_mimi = loaders.get_mimi(mimi_weight, device)

    # Text tokenizer
    tok_path = hf_hub_download(hf_repo, loaders.TEXT_TOKENIZER_NAME)
    text_tokenizer = sentencepiece.SentencePieceProcessor(tok_path)

    # Moshi LM (7B)
    moshi_weight = hf_hub_download(hf_repo, loaders.MOSHI_NAME)
    lm = loaders.get_moshi_lm(moshi_weight, device=device)
    lm.eval()

    frame_size = int(mimi.sample_rate / mimi.frame_rate)

    lm_gen = LMGen(
        lm,
        audio_silence_frame_cnt=int(0.5 * mimi.frame_rate),
        sample_rate=mimi.sample_rate,
        device=device,
        frame_rate=mimi.frame_rate,
    )

    # Streaming mode + warmup
    mimi.streaming_forever(1)
    other_mimi.streaming_forever(1)
    lm_gen.streaming_forever(1)

    for _ in range(4):
        chunk = torch.zeros(1, 1, frame_size, dtype=torch.float32, device=device)
        codes = mimi.encode(chunk)
        _ = other_mimi.encode(chunk)
        for c in range(codes.shape[-1]):
            tokens = lm_gen.step(codes[:, :, c : c + 1])
            if tokens is None:
                continue
            _ = mimi.decode(tokens[:, 1:9])
            _ = other_mimi.decode(tokens[:, 1:9])
    if device.type == "cuda":
        torch.cuda.synchronize()

    # Voice prompts
    import tarfile
    from pathlib import Path

    voices_tgz = hf_hub_download(hf_repo, "voices.tgz")
    voices_tgz = Path(voices_tgz)
    voices_dir = voices_tgz.parent / "voices"
    if not voices_dir.exists():
        with tarfile.open(voices_tgz, "r:gz") as tar:
            tar.extractall(path=voices_tgz.parent)

    _state.update(
        mimi=mimi,
        other_mimi=other_mimi,
        text_tokenizer=text_tokenizer,
        lm_gen=lm_gen,
        device=device,
        frame_size=frame_size,
        voices_dir=str(voices_dir),
        ready=True,
    )


def _wrap_system_tags(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("<system>") and cleaned.endswith("<system>"):
        return cleaned
    return f"<system> {cleaned} <system>"


# ---------------------------------------------------------------------------
# API routes
# ---------------------------------------------------------------------------

@api.get("/voices")
async def list_voices() -> dict:
    """Return the list of available voice presets."""
    return {"voices": VOICES, "default": DEFAULT_VOICE}


@api.post("/infer")
async def infer(data: dict) -> dict:
    """
    Run turn-based PersonaPlex inference.

    Input (JSON):
        audio_base64  : str   — WAV audio encoded as base64
        voice         : str   — voice prompt filename (e.g. "NATF2.pt")
        text_prompt   : str   — persona/system prompt
        temp_audio    : float — audio sampling temperature  (default 0.8)
        temp_text     : float — text sampling temperature   (default 0.7)
        topk_audio    : int   — audio top-k                 (default 250)
        topk_text     : int   — text top-k                  (default 25)
        seed          : int   — random seed (-1 = random)   (default -1)

    Output (JSON):
        audio_base64  : str   — response WAV audio as base64
        text          : str   — generated text transcript
        sample_rate   : int   — audio sample rate (24000)
    """
    import base64
    import tempfile
    import torch
    import numpy as np
    import sphn
    import random

    _ensure_models_loaded()

    mimi = _state["mimi"]
    other_mimi = _state["other_mimi"]
    text_tokenizer = _state["text_tokenizer"]
    lm_gen = _state["lm_gen"]
    device = _state["device"]
    frame_size = _state["frame_size"]
    voices_dir = _state["voices_dir"]

    # Parse input
    audio_b64 = data.get("audio_base64", "")
    voice = data.get("voice", DEFAULT_VOICE)
    text_prompt = data.get("text_prompt", DEFAULT_PROMPT)
    temp_audio = float(data.get("temp_audio", 0.8))
    temp_text = float(data.get("temp_text", 0.7))
    topk_audio = int(data.get("topk_audio", 250))
    topk_text = int(data.get("topk_text", 25))
    seed = int(data.get("seed", -1))

    if not audio_b64:
        return {"error": "audio_base64 is required"}

    # Decode input audio to a temp WAV
    audio_bytes = base64.b64decode(audio_b64)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        f.write(audio_bytes)
        input_path = f.name

    try:
        from moshi.models.lm import load_audio, _iterate_audio, encode_from_sphn

        # Seed
        if seed != -1:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
            random.seed(seed)
            np.random.seed(seed)

        # Configure sampling
        lm_gen.temp = temp_audio
        lm_gen.temp_text = temp_text
        lm_gen.top_k = topk_audio
        lm_gen.top_k_text = topk_text

        # Load voice prompt
        voice_path = os.path.join(voices_dir, voice)
        if not os.path.exists(voice_path):
            return {"error": f"Voice '{voice}' not found"}

        if lm_gen.voice_prompt != voice_path:
            if voice_path.endswith(".pt"):
                lm_gen.load_voice_prompt_embeddings(voice_path)
            else:
                lm_gen.load_voice_prompt(voice_path)

        # Set text prompt
        lm_gen.text_prompt_tokens = (
            text_tokenizer.encode(_wrap_system_tags(text_prompt))
            if text_prompt
            else None
        )

        # Reset streaming state for new conversation
        mimi.reset_streaming()
        other_mimi.reset_streaming()
        lm_gen.reset_streaming()

        # Run system prompts (voice + text injection)
        with torch.no_grad():
            lm_gen.step_system_prompts(mimi)
        mimi.reset_streaming()

        # Load user audio
        sample_rate = int(mimi.sample_rate)
        user_audio = load_audio(input_path, sample_rate)

        # Run inference frame by frame
        generated_frames = []
        generated_text = []
        total_samples = user_audio.shape[-1]

        with torch.no_grad():
            for user_encoded in encode_from_sphn(
                mimi,
                _iterate_audio(
                    user_audio,
                    sample_interval_size=lm_gen._frame_size,
                    pad=True,
                ),
                max_batch=1,
            ):
                for c in range(user_encoded.shape[-1]):
                    step_in = user_encoded[:, :, c : c + 1]
                    tokens = lm_gen.step(step_in)
                    if tokens is None:
                        continue
                    # Decode audio
                    pcm = mimi.decode(tokens[:, 1:9])
                    _ = other_mimi.decode(tokens[:, 1:9])
                    pcm = pcm.detach().cpu().numpy()[0, 0]
                    generated_frames.append(pcm)
                    # Decode text
                    text_token = tokens[0, 0, 0].item()
                    if text_token not in (0, 3):
                        piece = text_tokenizer.id_to_piece(text_token)
                        piece = piece.replace("\u2581", " ")
                        generated_text.append(piece)

        if not generated_frames:
            return {"error": "No audio frames generated"}

        # Assemble output audio
        output_pcm = np.concatenate(generated_frames, axis=-1)
        if output_pcm.shape[-1] > total_samples:
            output_pcm = output_pcm[:total_samples]
        elif output_pcm.shape[-1] < total_samples:
            pad_len = total_samples - output_pcm.shape[-1]
            output_pcm = np.concatenate(
                [output_pcm, np.zeros(pad_len, dtype=output_pcm.dtype)], axis=-1
            )

        # Encode output to WAV bytes
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            sphn.write_wav(f.name, output_pcm, sample_rate)
            output_path = f.name

        with open(output_path, "rb") as f:
            out_bytes = f.read()
        os.unlink(output_path)

        return {
            "audio_base64": base64.b64encode(out_bytes).decode("ascii"),
            "text": "".join(generated_text).strip(),
            "sample_rate": sample_rate,
        }

    finally:
        os.unlink(input_path)


# ---------------------------------------------------------------------------
# Local testing
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import asyncio

    async def _test():
        voices = await list_voices()
        print(f"Available voices: {voices}")

    asyncio.run(_test())
