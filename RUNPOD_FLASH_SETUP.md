# PersonaPlex on RunPod Flash

Deploy PersonaPlex (NVIDIA's 7B speech-to-speech model) as a serverless GPU endpoint on RunPod, with a local Gradio web interface.

## Architecture

```
┌─────────────────────┐         ┌──────────────────────────────┐
│   Your machine      │         │   RunPod Flash (GPU)         │
│                     │  HTTP   │                              │
│  Gradio UI (app.py) │ ──────► │  PersonaPlex 7B on RTX 4090 │
│  localhost:7860     │ ◄────── │  flash_serve.py              │
│                     │         │                              │
└─────────────────────┘         │  NetworkVolume: HF cache     │
                                └──────────────────────────────┘
```

- **flash_serve.py** — RunPod Flash load-balanced endpoint that loads the model, caches it across requests on a NetworkVolume, and exposes `/infer` and `/voices` routes.
- **app.py** — Local Gradio web UI. Records/uploads audio, sends it to the endpoint, plays back the model's spoken response.

## Prerequisites

- Python 3.10, 3.11, or 3.12 (3.13+ not supported by Flash)
- macOS or Linux
- A [RunPod account](https://www.runpod.io/) with credits loaded

## Quick Start

### 1. Install dependencies

```bash
pip install tetra-rp gradio
```

### 2. Authenticate with RunPod

```bash
flash login
```

This opens your browser to link your RunPod API key.

### 3. Deploy the endpoint

**Option A — Development mode** (local proxy, auto-redeploys on code changes):
```bash
flash run flash_serve.py
```

**Option B — Production deployment**:
```bash
flash deploy flash_serve.py
```

First deployment takes 30-60 seconds. The first *request* will additionally take
several minutes to download model weights (~14 GB) from HuggingFace and warm up
CUDA. Subsequent requests on the same worker are fast (weights cached on the
50 GB NetworkVolume).

### 4. Start the web UI

In a separate terminal:

```bash
python app.py
```

Open **http://localhost:7860** in your browser.

### 5. Use it

1. **Record or upload** a WAV audio clip (speak a question or statement).
2. **Choose a voice** from the dropdown (Natural or Varied, male or female).
3. **Set a persona prompt** (or use the default "wise teacher").
4. Click **Generate response**.
5. Listen to the model's spoken reply and read the transcript.

## Configuration

### GPU selection

In `flash_serve.py`, change the `gpu` parameter:

| Use case | Setting | VRAM | Cost |
|---|---|---|---|
| Default (recommended) | `GpuGroup.ADA_24` | 24 GB | ~$1.10/hr |
| More headroom | `GpuGroup.AMPERE_48` | 48 GB | ~$1.50/hr |
| Maximum performance | `GpuGroup.AMPERE_80` | 80 GB | ~$2.17/hr |

### Worker scaling

```python
workers=(0, 1)   # scale-to-zero, max 1 worker (default)
workers=(1, 3)   # always-on, up to 3 concurrent workers
```

### Idle timeout

```python
idle_timeout=300  # seconds before a worker scales down (default: 5 min)
```

## Voices

| Code | Description |
|---|---|
| NATF0–NATF3 | Natural female voices |
| NATM0–NATM3 | Natural male voices |
| VARF0–VARF4 | Varied female voices |
| VARM0–VARM4 | Varied male voices |

## Costs

With `workers=(0, 1)` and `idle_timeout=300`, you pay only when the endpoint is
actively processing. An RTX 4090 runs ~$1.10/hr on RunPod. A typical 10-second
audio inference takes a few seconds of GPU time.

## Troubleshooting

- **First request is slow**: Expected — model weights are downloading. Check the
  RunPod dashboard for worker logs.
- **Out of memory**: Switch to `GpuGroup.AMPERE_48` for 48 GB VRAM.
- **"Voice not found"**: Ensure the voice filename matches one from the `/voices`
  endpoint (e.g. `NATF2.pt`).
- **Flash deploy fails**: Check `flash status` and ensure you're on Python 3.10–3.12.
