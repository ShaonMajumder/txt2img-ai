# txt2img-ai

**Text-to-Image AI Generator in a Simple Chat-Based UI** — generate photorealistic images locally from natural-language prompts with live latent denoising previews, workflow selection, seed locking, and a persistent gallery/favorites studio.

The UI is built to surface the preview of inner workings of latent space / Denoising step-by-step —exposing the architecture in action, because a live visual demo shows how the system works far better than words alone.

*Offline, zero-cost text-to-image generation pipeline evolving from **ComfyUI CPU** inference (`Realistic Vision V5.1` + OpenVINO) through **GPU acceleration**, **targeted face refinement**, **local SD 1.5 LoRA training**, and **UI-based chat generation**.*

![demo](assets/demo.gif)

## Features

- Local Offline Text-to-Image Generation: Synthesize photorealistic images from natural-language positive and negative prompts directly on local CPU or NVIDIA CUDA GPU hardware with zero cloud APIs or subscription costs.
- Live Latent Space & Step-by-Step Denoising Preview: Stream real-time latent denoising previews and step/percentage progress over WebSockets before final VAE decoding completes.
- Multi-Workflow ComfyUI Integration: Dynamically load and switch between exported ComfyUI API workflows (CPU baseline, GPU acceleration, FaceDetailer refinement, and custom LoRA pipelines).
- Two-Phase Seed Exploration & Locking: Discover compositions using Randomize mode, then lock any promising seed (Use Exact Seed) to isolate and tune CFG scale, sampling steps, workflows, or prompt details.
- Persistent Session Gallery & SQLite Favorites: Automatically collect generated outputs in a live sidebar gallery, save favorite prompt/parameter presets with thumbnails to a local SQLite database, and reload presets with one click.
- Full-Screen Lightbox & Favorites Carousel Modal: Inspect generated images at full resolution, toggle compact or detailed favorite views, and browse saved presets using keyboard arrow keys.
- Automatic Composer State Persistence: Retain prompts, negative exclusions, selected workflows, steps, CFG, and seed settings across browser refreshes via localStorage.
- LAN-Ready Web Studio: Serve the FastAPI and WebSocket studio interface locally or across a private local network via a single Windows batch launcher.

## Quick Start: Running the UI Chat Studio (`chat_ui_txt2ing`)

Full details are documented in `docs/5-gpu_chat_app_comfyui_pipeline_integration_guide.md`. To launch the chat UI:

1. **Export API Workflow:** In ComfyUI, export your graph via **File $\rightarrow$ Export (API)** into `E:\localAI\agents\txt2img-ai\chat_ui_txt2ing\workflow_api_sd15_realistic_vision_v51_cpu_512.json`.
2. **Start ComfyUI Backend (Port `8188`):** Enable LAN access and live latent previews from `E:\localAI\ComfyUI`:
   ```powershell
   E:
   cd localAI\ComfyUI\
   .\.venv\Scripts\Activate.ps1
   python main.py --listen 0.0.0.0 --port 8188 --preview-method latent2rgb --enable-manager
   ```
3. **Launch the Chat UI (Port `8083`):** Run `start_txt2img_chat.bat` from `E:\localAI\agents\txt2img-ai\chat_ui_txt2ing\`:
   ```bat
   E:\localAI\agents\txt2img-ai\chat_ui_txt2ing\start_txt2img_chat.bat
   ```
4. **Open in Browser:** Visit **`http://127.0.0.1:8083`** locally (or **`http://<gpu-pc-ip>:8083`** on your Private LAN; ensure inbound TCP port `8083` is allowed in Windows Defender Firewall) and enter a prompt to stream live latent previews through to the final decoded image.

## Progression Roadmap: Reaching UI Chat Generation

To reach a responsive UI chat experience for generating images, the project progressed through five stages:

1. **Stage 1 — ComfyUI on CPU (`sd15_realistic_vision_v51_cpu_512`):** Built and verified the baseline $512 \times 512$ Stable Diffusion 1.5 (`Realistic_Vision_V5.1_fp16-no-ema.safetensors`) node graph on a laptop CPU (`--cpu --use-pytorch-cross-attention --enable-manager`, `comfyui_openvino`).

2. **Stage 2 — ComfyUI on GPU (`docs/2-comfyui_realistic_vision_v5_1_gpu_guide.md`):** Moved inference onto a GTX 1650 SUPER (4 GB VRAM) using PyTorch CUDA `cu130` (`torch 2.14.1+cu130`) and `dpmpp_2m` / `karras` sampling for faster local iteration.

3. **Stage 3 — Targeted Face Detail (`docs/3-facedetailer_journey_in_comfyui.md`):** Inserted `FaceDetailer` (`ComfyUI Impact Pack` + `ComfyUI Impact Subpack` with `bbox/face_yolov8m.pt`) between `VAE Decode` and `Save Image` so facial features receive a dedicated refinement pass.

4. **Stage 4 — Local SD 1.5 LoRA Training (`docs/4-project_sd_1_5_lora_training_journey.md`):** Trained low-rank UNet adapter checkpoints in `sd-scripts` (`1,300` steps across `10` epochs with `float32` stability) and evaluated `strength_model` scaling in ComfyUI.

5. **Stage 5 — UI-Based Chat Generation (`docs/5-gpu_chat_app_comfyui_pipeline_integration_guide.md`):** Integrated the ComfyUI pipeline into a UI-based chat application (`E:\localAI\agents\txt2img-ai\docs\5-gpu_chat_app_comfyui_pipeline_integration_guide.md`) for interactive prompt-driven image generation.

## Stage 1 Deep Dive: ComfyUI CPU Baseline (`sd15_realistic_vision_v51_cpu_512`)

`txt2img-ai` first established a reproducible local generative AI workflow capable of synthesizing photorealistic images from natural-language prompts directly on standard laptop CPU hardware—with no cloud APIs, subscriptions, or discrete GPU required.

* **Saved Workflow Name:** `sd15_realistic_vision_v51_cpu_512` (`sd15_realistic_vision_v51_cpu_512.json`)

* **Model Architecture:** Stable Diffusion 1.5 (`Realistic_Vision_V5.1_fp16-no-ema.safetensors`)

* **Execution Mode:** Local CPU inference (`--cpu --use-pytorch-cross-attention --enable-manager`)

* **Baseline Resolution:** $512 \times 512$ pixels

### Node Graph Architecture & Data Flow

```
[Load Checkpoint]
 ├── MODEL ───────────────────────────────────────────► [KSampler] (model)
 ├── CLIP ──► [CLIP Text Encode (Positive)] ──────────► [KSampler] (positive)
 ├── CLIP ──► [CLIP Text Encode (Negative)] ──────────► [KSampler] (negative)
 └── VAE  ──────────────────────────────────────────────────────────► [VAE Decode] (vae)

[Empty Latent Image (512x512)] ── LATENT ─────────────► [KSampler] (latent_image)
                                                             │
                                                          LATENT
                                                             ▼
                                                       [VAE Decode] (samples)
                                                             │
                                                           IMAGE
                                                             ▼
                                                       [Save Image]

```

### How This System Works (In Simple Words)

Think of this workflow like an **assembly line** that turns static noise and a text description into a finished picture on your CPU:

```
[Positive / Negative Prompts]
             │
             ▼
    [CLIP Text Encode] ──► Conditioning (what to draw / avoid)
                                      │
                                      ▼
[Empty Latent Image] ──► [KSampler (Denoising)] ──► [VAE Decode] ──► [Save Image]
 (starting latent)       (removes noise over          (decompresses      (human-viewable
                          steps with MODEL &           latent format to     preview & .png
                          conditioning)                human-previewable    file on disk)
                                                       image)

```

1. **Opening the Model Toolbox (`Load Checkpoint`):** Your checkpoint file (`Realistic_Vision_V5.1_fp16-no-ema.safetensors`) contains three main tools packed into one file:

   * **`MODEL` (the artist/painter):** Knows how to shape realistic details step by step.

   * **`CLIP` (the translator):** Turns your words into instructions the model understands.

   * **`VAE` (the image converter):** Translates between compact internal data ("latent" space) and a normal picture you can see.

2. **Starting with a Blank Canvas of Static (`Empty Latent Image`):** Instead of starting with a blank white image, the AI starts with a $512 \times 512$ block of random TV-static-like data (`LATENT`).

3. **Translating What You Want and Don't Want (`CLIP Text Encode`):**

   * The **Positive** prompt tells the AI what to create (for example, a person by a sunlit window).

   * The **Negative** prompt tells the AI what to avoid (for example, blurriness or extra fingers).

   * Both are sent to `KSampler` as guidance (`CONDITIONING`).

4. **Sculpting the Image Step by Step (`KSampler`):** `KSampler` takes the static (`latent_image`), the painter (`MODEL`), and your positive/negative instructions, and cleans up the static over **20 steps** (`steps: 20`). Each step removes a bit of noise and adds realistic shapes, lighting, and texture.

5. **Turning Internal Data into a Real Picture (`VAE Decode`):** During sampling, the image exists in a compressed internal format (`LATENT`). `VAE Decode` uses `VAE` to unpack that data into a standard visible picture (`IMAGE`).

6. **Saving Your Result (`Save Image`):** Finally, `Save Image` shows the finished picture on screen and saves a `.png` copy in your output folder so you can view or reuse it later.

### Understanding Latent Space

#### What Is a Latent?

A **latent** (or **latent tensor**) is a compressed, behind-the-scenes "blueprint" of an image rather than the raw red, green, and blue pixels you see on screen. It still stores what the picture looks like—layout, subjects, lighting, and style—in a compact mathematical shorthand that the AI can edit directly.

#### Why Models Work in Latent Space

* **Fewer Numbers to Calculate:** A standard $512 \times 512$ color image has $512 \times 512 \times 3 = 786,432$ pixel values. In Stable Diffusion 1.5, that same image compresses down to a smaller $64 \times 64$ grid with $4$ channels ($64 \times 64 \times 4 = 16,384$ values)—nearly **48x fewer values** per step.

* **Faster CPU Execution & Lower RAM Usage:** Doing 20 denoising steps on every single pixel would take much longer and use far more memory, especially on a laptop CPU. Working in latent space makes local generation practical and fast.

#### What a Latent Image Looks Like & How Denoising Works in Steps

If you peek inside the pipeline while it runs, what you see depends on **whether you look at raw latent channels or decode the latent with the VAE**:

* **Raw latent tensor (un-decoded):** The $64 \times 64 \times 4$ latent has 4 abstract feature channels rather than human Red-Green-Blue (RGB) colors. Looking directly at raw channels shows colorful, grainy, or abstract blocks—meaningful to the neural network, not yet a normal photo.

* **Decoded intermediate latent (passed through `VAE Decode`):** Decoding the latent at any step turns that compressed state into a human-viewable preview of what the AI currently "sees":

```
Step 0 (Start)       Steps 1–6 (Early)      Steps 7–14 (Middle)     Steps 15–20 (Final)
Pure random noise  ──► Coarse blobs &     ──► Subject pose, light,  ──► Sharp edges, skin/
(Empty Latent)       color layout emerge     & scene structure lock     fabric & fine detail

```

1. **Step 0 — Pure Noise (`Empty Latent Image`):** Starts as random Gaussian noise with no recognizable subject yet.

2. **Early Steps (Steps \~1–6) — Broad Composition:** `KSampler` and `MODEL` follow your prompt (`CONDITIONING`) to carve out rough color zones, background vs. foreground areas, and coarse shapes.

3. **Middle Steps (Steps \~7–14) — Structure & Lighting:** Heavy grain clears out; body/face proportions, camera framing, and light direction take clear shape.

4. **Late Steps (Steps \~15–20) — Fine Texture & Polish:** High-frequency details—eyes, hair strands, fabric weave, and natural lighting transitions—resolve cleanly before the final `VAE Decode`.

*(Note: Standard ComfyUI runs `VAE Decode` once after `KSampler` finishes to save CPU/RAM time; if you ever inspect intermediate steps via a preview/latent-tap workflow or script, you see this exact progression.)*

##### Step-by-Step Denoising Visual Examples (`assets/`)

 *`assets/denoise.jpg` — Step-by-step progression from high-noise blocks to a defined portrait and hat.*

 *`assets/denoise-2.jpg` — Step-by-step progression from noise into warm lighting, arches, and pillars.*

 *`assets/denoise-3.jpg` — Step-by-step progression from abstract noise into clear facial and texture detail.*

##### References for Understanding Latent Space & Diffusion Models

* [Latent Diffusion Models: Components and Denoising Steps](https://victordibia.com/blog/stable-diffusion-denoising/) — Visual walkthrough of decoded latent previews across denoising steps alongside the VAE and denoising model pipeline.

* [Step by Step Visual Introduction to Diffusion Models (Medium)](https://medium.com/@kemalpiro/step-by-step-visual-introduction-to-diffusion-models-235942d2f15c) — Step-by-step visual guide to forward/reverse diffusion and noise removal.

* [1401 Introduction to Latent Diffusion Models (QUT GenAI Lab Notebook)](https://colab.research.google.com/github/QUT-GenAI-Lab/genai-explained/blob/main/notebooks/1401%20Introduction%20to%20Latent%20Diffusion%20Models.ipynb) — Hands-on notebook covering latent space compression, VAE encoding/decoding, and denoising mechanics.

#### How Latent Flows Through Your ComfyUI Graph

1. **`Empty Latent Image` (`512 × 512`):** Creates the starting compressed noise canvas (`LATENT`) that sets the target image dimensions.

2. **`KSampler`:** Takes that starting `LATENT`, uses `MODEL` plus your `positive` and `negative` `CONDITIONING` to remove noise over 20 steps, and outputs a cleaned `LATENT` blueprint.

3. **`VAE Decode`:** Takes the finished `LATENT` from `KSampler` and the `VAE` from `Load Checkpoint`, unpacks the compressed blueprint into full pixel space (`IMAGE`), and passes it to `Save Image`.

> **In short:** `KSampler` paints in compressed *latent* shorthand, and `VAE Decode` translates the finished shorthand into real pixels.

### Current Node Wiring

```
flowchart LR
    subgraph Left["Inputs & Conditioning"]
        direction TB
        ckpt["<b>Load Checkpoint</b><br/>CheckpointLoaderSimple (ID: 1)<br/>Realistic_Vision_V5.1_fp16-no-ema.safetensors"]
        latent["<b>Empty Latent Image</b><br/>EmptyLatentImage (ID: 4)<br/>width: 512 | height: 512 | batch_size: 1"]
        pos["<b>CLIP Text Encode (Prompt) [Positive]</b><br/>CLIPTextEncode (ID: 2)"]
        neg["<b>CLIP Text Encode (Prompt) [Negative]</b><br/>CLIPTextEncode (ID: 3)"]
    end

    subgraph Center["Denoising Stage"]
        direction TB
        ksampler["<b>KSampler</b> (ID: 5)<br/>steps: 20 | cfg: 8.0 | euler | simple | denoise: 1.00"]
    end

    subgraph Right["Decoding & Output"]
        direction TB
        decode["<b>VAE Decode</b><br/>VAEDecode (ID: 6)"]
        save["<b>Save Image</b><br/>SaveImage (ID: 7)<br/>filename_prefix: ComfyUI"]
    end

    ckpt -->|"Link 1 · MODEL (purple) → model"| ksampler
    ckpt -->|"Link 2 · CLIP (yellow) → clip"| pos
    ckpt -->|"Link 4 · CLIP (yellow) → clip"| neg
    ckpt -->|"Link 3 · VAE (red) → vae"| decode

    latent -->|"Link 6 · LATENT (pink) → latent_image"| ksampler
    pos -->|"Link 9 · CONDITIONING (yellow) → positive"| ksampler
    neg -->|"Link 10 · CONDITIONING (yellow) → negative"| ksampler

    ksampler -->|"Link 11 · LATENT (pink) → samples"| decode
    decode -->|"Link 5 · IMAGE (blue) → images"| save

    linkStyle 0 stroke:#a855f7,stroke-width:2px
    linkStyle 1,2,5,6 stroke:#eab308,stroke-width:2px
    linkStyle 3 stroke:#ef4444,stroke-width:2px
    linkStyle 4,7 stroke:#ec4899,stroke-width:2px
    linkStyle 8 stroke:#3b82f6,stroke-width:2px

```

1. **Load Checkpoint** (`Realistic_Vision_V5.1_fp16-no-ema.safetensors`)

   * **`MODEL`** (purple) $\rightarrow$ **KSampler** `model`

   * **`CLIP`** (yellow) $\rightarrow$ **CLIP Text Encode (Prompt)** \[Positive, bottom-left\] `clip` and **CLIP Text Encode (Prompt)** \[Negative, bottom-right\] `clip`

   * **`VAE`** (red) $\rightarrow$ **VAE Decode** `vae`

2. **Empty Latent Image** (`width: 512`, `height: 512`, `batch_size: 1`)

   * **`LATENT`** (pink) $\rightarrow$ **KSampler** `latent_image`

3. **CLIP Text Encode (Prompt)** (two instances)

   * Positive prompt (`CONDITIONING`, yellow) $\rightarrow$ **KSampler** `positive`

   * Negative prompt (`CONDITIONING`, yellow) $\rightarrow$ **KSampler** `negative`

4. **KSampler** (`steps: 20`, `cfg: 8.0`, `sampler_name: euler`, `scheduler: simple`, `denoise: 1.00`, randomized seed)

   * **`LATENT`** (pink) $\rightarrow$ **VAE Decode** `samples`

5. **VAE Decode**

   * **`IMAGE`** (blue) $\rightarrow$ **Save Image** `images` (`filename_prefix: ComfyUI`)

![nodes workflow](assets/localAI-2026-11-28_21-44.png)

## Prompt & Tuning Notes

* **Positive Prompt Example:** `candid photograph of a person standing by a sunlit window, natural daylight, 50mm lens, realistic skin texture`

* **Negative Prompt Hygiene:** Keep exclusions direct (e.g., `blurry, low quality, deformed, extra fingers`) rather than wrapping them in labels like `exclusions (...)`, since literal text can influence conditioning.

* **Parameter Tuning:** Lowering `cfg` from `8.0` to `6.0` or switching to `dpmpp_2m` with the `karras` scheduler can produce softer, more natural tonal transitions on Realistic Vision V5.1.

### Troubleshooting & Verification Log

* **Missing `samples` Input Fixed:** During initial graph assembly, **VAE Decode** flagged a missing-connection validation error on `samples` until the pink **`LATENT`** output of **KSampler** was wired to **VAE Decode** `samples`.

* **End-to-End CPU Render Verified:** Executed a full $512 \times 512$ text-to-image run (`0 active` queued jobs remaining upon completion), decoding a sunlit window side-profile portrait inside **Save Image**.

## Hardware & Runtime Environment

* **Processor:** Intel Core i5-10310U

* **Memory:** `~15.78 GB` / `16,157 MB` RAM (`vram state: DISABLED`, running on `cpu`)

* **Runtime:** Python `3.13.7` virtual environment (`.venv`) in `E:\localAI\ComfyUI`

* **Engine:** ComfyUI `0.46.0` served locally at `http://127.0.0.1:8188`

* **Extensions:** `comfyui_openvino` + built-in `comfyui-manager`

## Quick Start After Restart (Daily Launch)

Whenever you restart your PC or open a new PowerShell window, you do **not** need to re-clone or reinstall dependencies. Run:

```
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
Set-Location -Path "E:\localAI\ComfyUI"
.\.venv\Scripts\Activate.ps1
python main.py --cpu --use-pytorch-cross-attention --enable-manager

```

1. **Wait for Startup:** Keep PowerShell open while ComfyUI initializes and prints the local server URL.

2. **Open the Web UI:** Navigate to `http://127.0.0.1:8188` in your browser.

3. **Load the Saved Workflow:** Open the ComfyUI workflow sidebar/menu and load **`sd15_realistic_vision_v51_cpu_512`** (`sd15_realistic_vision_v51_cpu_512.json`) to restore all nodes and connections.

4. **Stop the Server:** Press `Ctrl + C` in PowerShell when finished.

## Stages 2–5: GPU, Face Detail, LoRA Training & UI Chat Integration (`docs/`)

### Stage 2: NVIDIA CUDA 13 (`cu130`) GPU Workflow (`docs/2-comfyui_realistic_vision_v5_1_gpu_guide.md`)

* **Target Setup:** `sd15_realistic_vision_v51_gpu_512` on a GTX 1650 SUPER (4 GB VRAM, Compute Capability `7.5`, Driver `621.47`) with Ryzen 5 3600 and 32 GB RAM in ComfyUI (`E:\localAI\ComfyUI`, `.venv`).

* **Stack & Launch:** Installs PyTorch `cu130` (`torch 2.14.1+cu130`) and `comfyui-manager`, places `Realistic_Vision_V5.1_fp16-no-ema.safetensors` in `models\checkpoints`, and launches with `python main.py --enable-manager` (or `--lowvram --enable-manager` when VRAM headroom is tight).

* **Sampling Defaults:** Typically uses `20` steps at `512 × 512`, `cfg` around `5.5`–`7.0` with `dpmpp_2m` and `karras`, saving outputs to `E:\localAI\ComfyUI\output`.

### Stage 3: Targeted Face Refinement with `FaceDetailer` (`docs/3-facedetailer_journey_in_comfyui.md`)

* **Workflow:** `sd15_realistic_vision_v51_gpu_facedetailer.json` (tested at `512 × 768` base resolution) inserts `FaceDetailer` between `VAE Decode` and `Save Image` so facial features receive a focused refinement pass instead of relying on a small region of the full frame.

* **Dependencies & Wiring:** Installed via **Nodes Manager** (`ComfyUI Impact Pack` + `ComfyUI Impact Subpack`) with `bbox/face_yolov8m.pt` wired into `bbox_detector`, routing `IMAGE`, `MODEL`, `CLIP`, `VAE`, `positive`, and `negative` into `FaceDetailer` (`guide_size: 512`, `max_size: 1024`, `steps: 12`, `cfg: 6`, `dpmpp_2m`, `karras`, `denoise: 0.3`).

* **Hardware Guardrails:** Use `--lowvram --enable-manager` on 4 GB VRAM if detector + detailer passes exceed VRAM, or keep resolutions/passes modest on CPU.

### Stage 4: Local SD 1.5 LoRA Training & Evaluation (`docs/4-project_sd_1_5_lora_training_journey.md`)

* **How LoRA Works:** Trains compact low-rank adapter matrices (`lora_down` and `lora_up`, \~18.1 MB `.safetensors` files) on frozen base weights so concepts can be toggled and scaled (`strength_model`) at inference time in ComfyUI without modifying the base checkpoint.

* **Step Math & Training Loop:** `13` images $\times$ `10` repeats = `130` steps/epoch $\times$ `10` epochs = `1,300` total steps (`260` steps per saved checkpoint at intervals of `2` epochs), updating UNet weights (`"text_encoder_lr": 0`, `learning_rate: 3e-5`, `max_bucket_reso: 512`) in `sd-scripts` (`E:\localAI\sd-scripts\venv`).

* **Stability & ComfyUI Testing:** Switching `"mixed_precision"` from `"fp16"` to `"no"` (`float32` on `cuda:0`) resolved recurring `avr_loss=nan` runs across all `1,300` steps; testing checkpoints in `E:\localAI\ComfyUI\models\loras` via `LoraLoaderModelOnly` (`MODEL` path) with a fixed seed and `<trigger>,` showed higher weights (`1.00`) over-applying coverage while mid-range weights (`~0.75`) on earlier/late checkpoints balanced concept trigger strength against secondary dataset details.

### Stage 5: UI-Based Chat App & ComfyUI Pipeline Integration (`docs/5-gpu_chat_app_comfyui_pipeline_integration_guide.md`)

* **Reference Guide:** `E:\localAI\agents\txt2img-ai\docs\5-gpu_chat_app_comfyui_pipeline_integration_guide.md` (`docs/5-gpu_chat_app_comfyui_pipeline_integration_guide.md`).

* **Role in the Journey:** Serves as the 5th stage after ComfyUI CPU, GPU, `FaceDetailer`, and LoRA training, connecting the underlying GPU ComfyUI generation workflow to a UI chat interface for generating images from prompts.

## For Recruiters & Hiring Teams

**Shaon Majumder** — Senior Software Engineer (Platform, AI, Systems & Architecture)

* **Experience:** 9 years in software engineering and 5 years in robotics, focused on system design, scalability, and technical leadership—alongside breaking down complex concepts so teams can adopt them quickly.

* **Target Roles:** Senior/Staff Software Engineer, AI/Platform Architect, or Technical Lead opportunities.

* **LinkedIn:** [linkedin.com/in/shaonmajumder](https://www.linkedin.com/in/shaonmajumder/)

* **Email:** [smazoomder@gmail.com](mailto:smazoomder@gmail.com)