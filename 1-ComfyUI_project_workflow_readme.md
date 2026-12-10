# Realistic Vision V5.1 — CPU Text-to-Image Workflow

## Suggested Workflow Name

**`sd15_realistic_vision_v51_cpu_512`** *(or **`Realistic Vision V5.1 - CPU Text-to-Image (512x512)`** in ComfyUI)*

This name captures:

* **Base & Checkpoint:** SD 1.5 architecture using `Realistic_Vision_V5.1_fp16-no-ema.safetensors`
* **Execution Target:** CPU mode (`--cpu --use-pytorch-cross-attention --enable-manager`)
* **Test Resolution:** `512 × 512` pixels

***

## Hardware & Runtime Environment

* **CPU:** Intel Core i5-10310U
* **Memory:** `~15.78 GB` / `16,157 MB` RAM (`vram state: DISABLED`, running on `cpu`)
* **Environment:** Python `3.13.7` virtual environment (`.venv`) in `E:\localAI\ComfyUI`
* **ComfyUI Version:** `0.46.0` running locally at `http://127.0.0.1:8188`
* **Custom Nodes:** `comfyui_openvino` active alongside built-in manager support (`comfyui-manager`)

***

## Setup & Installation Steps

### 1. Prepare PowerShell Execution Policy and Project Directory

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
New-Item -ItemType Directory -Path "E:\localAI" -Force
Set-Location -Path "E:\localAI"
git clone https://github.com/Comfy-Org/ComfyUI.git
Set-Location -Path "E:\localAI\ComfyUI"
```

### 2. Create and Activate the Virtual Environment (`.venv`)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

### 3. Install CPU PyTorch and ComfyUI Dependencies

```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### 4. Initial CPU Launch & Web UI Verification

```powershell
python main.py --cpu
```

After startup completes, open `http://127.0.0.1:8188` in your browser to confirm the ComfyUI interface loads.

### 5. Install Custom Nodes (`ComfyUI-Manager` & `comfyui_openvino`)

```powershell
Set-Location -Path "E:\localAI\ComfyUI\custom_nodes"
git clone https://github.com/ltdrdata/ComfyUI-Manager.git
git clone https://github.com/openvino-dev-samples/comfyui_openvino.git
Set-Location -Path "E:\localAI\ComfyUI\custom_nodes\comfyui_openvino"
pip install -r requirements.txt
Set-Location -Path "E:\localAI\ComfyUI"
```

### 6. Download the Checkpoint from Hugging Face

Download `Realistic_Vision_V5.1_fp16-no-ema.safetensors` from Hugging Face:
`https://huggingface.co/SG161222/Realistic_Vision_V5.1_noVAE/blob/main/Realistic_Vision_V5.1_fp16-no-ema.safetensors`

Place the `.safetensors` file in:
`E:\localAI\ComfyUI\models\checkpoints`

*(Note: Hugging Face `blob/main/...` links open the file page in a browser; use the download button or the `resolve/main/` direct file URL so you save the actual binary `.safetensors` file and verify its size is non-empty before loading it in **Load Checkpoint**.)*

### 7. Resolving the `ComfyUI-Manager` Folder Conflict & Launching

When launching with `--enable-manager`, a legacy cloned `ComfyUI-Manager` folder in `custom_nodes` can conflict with built-in/package manager handling. To fix this:

1. Remove the legacy `ComfyUI-Manager` folder from `E:\localAI\ComfyUI\custom_nodes` (for example, `Remove-Item -Recurse -Force "E:\localAI\ComfyUI\custom_nodes\ComfyUI-Manager"`).
2. Ensure `comfyui-manager` is up to date in `.venv` and start ComfyUI with cross-attention and manager flags enabled:

```powershell
Set-Location -Path "E:\localAI\ComfyUI"
pip install -U comfyui-manager
python main.py --cpu --use-pytorch-cross-attention --enable-manager
```

*(Whenever you open a new PowerShell window later, re-activate `.venv` with `.\.venv\Scripts\Activate.ps1` inside `E:\localAI\ComfyUI` before running `python main.py ...`.)*

***

## What Is Happening with the Connections and Nodes

### 1. Connection & Error Resolution

Previously, **VAE Decode** was highlighted in red with a missing-input error on `samples` because the pink **`LATENT`** output from **KSampler** was not yet connected to **VAE Decode**'s **`samples`** input. Once that pink connection was completed, all validation errors cleared and the graph executed end-to-end.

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

### 3. Execution Status

* **Completed First Render:** The queue is back to **`0 active`** with the **Run** button active and ready for new jobs.
* **End-to-End Pipeline Verified:** Denoised latents passed from **KSampler** to **VAE Decode** and decoded into the final RGB image preview displayed inside **Save Image** (a side-profile portrait lit by a bright window).

***

## Prompt & Parameter Notes

* **Positive Prompt:** Describes a candid photograph of a person standing by a sunlit window with natural daylight, a 50mm lens, and realistic skin texture.
* **Negative Prompt Tip:** Currently contains `exclusions (blurry, low quality, deformed, extra fingers).`; keep exclusions clean (such as `blurry, low quality, deformed, extra fingers`) without wrapper words like `exclusions (...)`, as literal text can influence conditioning.
* **Tuning Tip:** If images look over-contrasted or overly pushed at `512 × 512`, try lowering `cfg` from `8.0` to `6.0` or testing `dpmpp_2m` with `karras`.
* **Workflow Save Tip:** Save your canvas graph via ComfyUI's workflow menu (e.g., as `sd15_realistic_vision_v51_cpu_512.json`) so you can reload it without re-wiring nodes.

***

## Output Location

Generated images are displayed on the **Save Image** node upon completion and saved locally under:
`E:\localAI\ComfyUI\output`

## Quick Start After Restart (Daily Launch)

Whenever you restart your PC or op:en a new terminal window, you do not need to re-clone or reinstall anything. Run these commands in PowerShell

```cmd
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
Set-Location -Path "E:\localAI\ComfyUI"
.\.venv\Scripts\Activate.ps1
python main.py --cpu --use-pytorch-cross-attention --enable-manager
```

- Wait for Startup: Keep the PowerShell window open while ComfyUI initializes and prints the local server address.

- Open the Web UI: Visit http://127.0.0.1:8188 in your browser.

- Load Your Saved Workflow: Open the workflow sidebar/menu in ComfyUI and select sd15_realistic_vision_v51_cpu_512 (or load sd15_realistic_vision_v51_cpu_512.json) to restore all nodes and connections immediately.

- Stop ComfyUI When Done: Press Ctrl + C inside the PowerShell window to cleanly shut down the local server.