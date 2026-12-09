# txt2img-ai

Offline, zero-cost text-to-image generation pipeline built with **ComfyUI**, **Stable Diffusion 1.5 (`Realistic Vision V5.1`)**, and **OpenVINO** CPU optimization.

![localAI-2026-11-28_21-44.png](localAI-2026-11-28_21-44.png)
## Overview

`txt2img-ai` demonstrates a reproducible local generative AI workflow capable of synthesizing photorealistic images from natural-language prompts directly on standard laptop CPU hardware—with no cloud APIs, subscriptions, or discrete GPU required.

* **Saved Workflow Name:** `sd15_realistic_vision_v51_cpu_512` (`sd15_realistic_vision_v51_cpu_512.json`)
* **Model Architecture:** Stable Diffusion 1.5 (`Realistic_Vision_V5.1_fp16-no-ema.safetensors`)
* **Execution Mode:** Local CPU inference (`--cpu --use-pytorch-cross-attention --enable-manager`)
* **Baseline Resolution:** $512 \times 512$ pixels

## Node Graph Architecture & Data Flow

```text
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

#### How Latent Flows Through Your ComfyUI Graph
1. **`Empty Latent Image` (`512 × 512`):** Creates the starting compressed noise canvas (`LATENT`) that sets the target image dimensions.
2. **`KSampler`:** Takes that starting `LATENT`, uses `MODEL` plus your `positive` and `negative` `CONDITIONING` to remove noise over 20 steps, and outputs a cleaned `LATENT` blueprint.
3. **`VAE Decode`:** Takes the finished `LATENT` from `KSampler` and the `VAE` from `Load Checkpoint`, unpacks the compressed blueprint into full pixel space (`IMAGE`), and passes it to `Save Image`.

> **In short:** `KSampler` paints in compressed *latent* shorthand, and `VAE Decode` translates the finished shorthand into real pixels.

---

### 2. Current Node Wiring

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

---

---

## Prompt & Tuning Notes

* **Positive Prompt Example:** `candid photograph of a person standing by a sunlit window, natural daylight, 50mm lens, realistic skin texture`
* **Negative Prompt Hygiene:** Keep exclusions direct (e.g., `blurry, low quality, deformed, extra fingers`) rather than wrapping them in labels like `exclusions (...)`, since literal text can influence conditioning.
* **Parameter Tuning:** Lowering `cfg` from `8.0` to `6.0` or switching to `dpmpp_2m` with the `karras` scheduler can produce softer, more natural tonal transitions on Realistic Vision V5.1.

### Troubleshooting & Verification Log

* **Missing `samples` Input Fixed:** During initial graph assembly, **VAE Decode** flagged a missing-connection validation error on `samples` until the pink **`LATENT`** output of **KSampler** was wired to **VAE Decode** `samples`.
* **End-to-End CPU Render Verified:** Executed a full $512 \times 512$ text-to-image run (`0 active` queued jobs remaining upon completion), decoding a sunlit window side-profile portrait inside **Save Image**.

---

## Hardware & Runtime Environment

* **Processor:** Intel Core i5-10310U
* **Memory:** `~15.78 GB` / `16,157 MB` RAM (`vram state: DISABLED`, running on `cpu`)
* **Runtime:** Python `3.13.7` virtual environment (`.venv`) in `E:\localAI\ComfyUI`
* **Engine:** ComfyUI `0.46.0` served locally at `http://127.0.0.1:8188`
* **Extensions:** `comfyui_openvino` + built-in `comfyui-manager`

---

## Quick Start After Restart (Daily Launch)

Whenever you restart your PC or open a new PowerShell window, you do **not** need to re-clone or reinstall dependencies. Run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
Set-Location -Path "E:\localAI\ComfyUI"
.\.venv\Scripts\Activate.ps1
python main.py --cpu --use-pytorch-cross-attention --enable-manager
```

1. **Wait for Startup:** Keep PowerShell open while ComfyUI initializes and prints the local server URL.
2. **Open the Web UI:** Navigate to `http://127.0.0.1:8188` in your browser.
3. **Load the Saved Workflow:** Open the ComfyUI workflow sidebar/menu and load **`sd15_realistic_vision_v51_cpu_512`** (`sd15_realistic_vision_v51_cpu_512.json`) to restore all nodes and connections.
4. **Stop the Server:** Press `Ctrl + C` in PowerShell when finished.


---
## For Recruiters & Hiring Teams

**Shaon Majumder** — Senior Software Engineer (Platform, AI, Systems & Architecture)

- **Experience:** 9 years in software engineering and 5 years in robotics, focused on system design, scalability, and technical leadership—alongside breaking down complex concepts so teams can adopt them quickly.
- **Target Roles:** Senior/Staff Software Engineer, AI/Platform Architect, or Technical Lead opportunities.
- **LinkedIn:** [linkedin.com/in/shaonmajumder](https://www.linkedin.com/in/shaonmajumder/)
- **Email:** [smazoomder@gmail.com](mailto:smazoomder@gmail.com)