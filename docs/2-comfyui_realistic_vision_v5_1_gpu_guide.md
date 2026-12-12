# Realistic Vision V5.1 — NVIDIA GPU (CUDA 13 / `cu130`) Text-to-Image Workflow

## Suggested Workflow Name

**`sd15_realistic_vision_v51_gpu_512`** _(or **`Realistic Vision V5.1 - GPU Text-to-Image (512x512)`** in ComfyUI)_

This name captures:

- **Base & Checkpoint:** SD 1.5 architecture using `Realistic_Vision_V5.1_fp16-no-ema.safetensors`

- **Execution Target:** NVIDIA CUDA GPU mode (`cu130`, `--enable-manager` / `--lowvram` for 4 GB VRAM)

- **Test Resolution:** `512 × 512` pixels

## Hardware & Runtime Environment

- **Host Machine:** `DESKTOP-B17NF50` (Windows 10 Pro 64-bit)

- **GPU:** NVIDIA GeForce **GTX 1650 SUPER** (`4096 MiB` / `4 GB` VRAM, CUDA Compute Capability `7.5`, Driver `621.47` supporting CUDA `13.x`)

- **CPU:** AMD Ryzen 5 3600 (6 Cores / 12 Threads)

- **System Memory:** `31.95 GB` (`32 GB` DDR4 RAM)

- **Environment:** Python `3.11.0` virtual environment (`.venv`) in `E:\localAI\ComfyUI`

- **ComfyUI Server:** Running locally at `http://127.0.0.1:8188`

## Fresh Installation Steps (NVIDIA CUDA 13 / `cu130`)

### 1. Update the NVIDIA Graphics Driver for CUDA 13.x

Search `GeForce GTX 1650 SUPER | Windows 10 64-bit` on NVIDIA's driver portal (`https://www.nvidia.com/en-us/geforce/drivers/`) and download **GeForce Game Ready Driver `621.47`** (WHQL):
`https://us.download.nvidia.com/Windows/621.47/621.47-desktop-win10-win11-64bit-international-dch-whql.exe`

Run the installer with active GPU applications closed (selecting a clean installation if desired), restart Windows if prompted, and verify the driver and CUDA support in PowerShell:

```powershell
nvidia-smi
```

_(Note: A separate standalone CUDA Toolkit installation is not required for standard PyTorch/ComfyUI usage because PyTorch's `cu130` wheels bundle their CUDA runtime libraries.)_

### 2. Prepare PowerShell Execution Policy and Project Directory

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
New-Item -ItemType Directory -Path "E:\localAI" -Force
Set-Location -Path "E:\localAI"
git clone https://github.com/Comfy-Org/ComfyUI.git
Set-Location -Path "E:\localAI\ComfyUI"
```

### 3. Create and Activate the Virtual Environment (`.venv`)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

### 4. Install CUDA 13 PyTorch (`cu130`) and ComfyUI Dependencies

Install `torch`, `torchvision`, and `torchaudio` from the `cu130` wheel index inside `.venv` (choosing `cu130` for compatibility and stability on your Turing `sm_75` / 4 GB GPU rather than chasing experimental `cu135` builds):

```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
```

If upgrading an existing `.venv` from a previous PyTorch build, uninstall the old packages first before running the `cu130` install:

```powershell
pip uninstall -y torch torchvision torchaudio
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130
```

Verify that PyTorch detects your NVIDIA GPU under `cu130`:

```powershell
python -c "import torch; print(torch.__version__, 'CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Expected output example:
`2.x.x+cu130 CUDA: True NVIDIA GeForce GTX 1650 SUPER`
In my case: `2.14.1+cu130 CUDA: True NVIDIA GeForce GTX 1650 SUPER`

### 5. Initial GPU Launch & Web UI Verification

```powershell
python main.py
```

After startup completes, open `http://127.0.0.1:8188` in your browser to confirm the ComfyUI interface loads and detects your GTX 1650 SUPER in the terminal logs without CUDA version mismatch warnings. Press `Ctrl + C` in PowerShell when ready to install the manager package.

### 6. Install ComfyUI Manager (`comfyui-manager`)

Install `comfyui-manager` directly into your `.venv` (avoid cloning legacy `ComfyUI-Manager` or Intel-only `comfyui_openvino` folders into `custom_nodes`):

```powershell
Set-Location -Path "E:\localAI\ComfyUI"
pip install -U comfyui-manager
```

### 7. Download the Checkpoint from Hugging Face

Download `Realistic_Vision_V5.1_fp16-no-ema.safetensors` from Hugging Face:
`https://huggingface.co/SG161222/Realistic_Vision_V5.1_noVAE/blob/main/Realistic_Vision_V5.1_fp16-no-ema.safetensors`

Place the `.safetensors` file in:
`E:\localAI\ComfyUI\models\checkpoints`

_(Note: Hugging Face `blob/main/...` links open the file page in a browser; use the download button or the `resolve/main/` direct file URL so you save the actual binary `.safetensors` file and verify its size is non-empty before loading it in **Load Checkpoint**.)_

### 8. Launch ComfyUI with Manager Enabled (GPU Mode)

```powershell
Set-Location -Path "E:\localAI\ComfyUI"
python main.py --enable-manager
```

_(4 GB VRAM Tip: For standard `512 × 512` SD 1.5 generation, `python main.py --enable-manager` works smoothly. If you upscale, use larger resolutions, or add ControlNets/LoRAs and encounter an out-of-memory error, launch with `python main.py --lowvram --enable-manager` to offload unused model weights cleanly to your `32 GB` system RAM.)_

## Node Wiring & Workflow Setup

### 1. Required Node Connections

1. **Load Checkpoint** (`Realistic_Vision_V5.1_fp16-no-ema.safetensors`)
   - **`MODEL`** (purple) $\rightarrow$ **KSampler** `model`

   - **`CLIP`** (yellow) $\rightarrow$ **CLIP Text Encode (Prompt)** \[Positive\] `clip` and **CLIP Text Encode (Prompt)** \[Negative\] `clip`

   - **`VAE`** (red) $\rightarrow$ **VAE Decode** `vae`

2. **Empty Latent Image** (`width: 512`, `height: 512`, `batch_size: 1`)
   - **`LATENT`** (pink) $\rightarrow$ **KSampler** `latent_image`

3. **CLIP Text Encode (Prompt)** (two instances)
   - Positive prompt (`CONDITIONING`, yellow) $\rightarrow$ **KSampler** `positive`

   - Negative prompt (`CONDITIONING`, yellow) $\rightarrow$ **KSampler** `negative`

4. **KSampler** (`steps: 20`, `cfg: 7.0`, `sampler_name: dpmpp_2m`, `scheduler: karras`, `denoise: 1.00`, randomized seed)
   - **`LATENT`** (pink) $\rightarrow$ **VAE Decode** `samples`

5. **VAE Decode**
   - **`IMAGE`** (blue) $\rightarrow$ **Save Image** `images` (`filename_prefix: ComfyUI`)

_(Troubleshooting Note: Ensure the pink **`LATENT`** output from **KSampler** is connected to **VAE Decode**'s **`samples`** input so the graph executes without validation errors.)_

## Prompt & Parameter Notes

- **Positive Prompt:** Describes a candid photograph of a person standing by a sunlit window with natural daylight, a 50mm lens, and realistic skin texture.

- **Negative Prompt Tip:** Keep exclusions clean (such as `blurry, low quality, deformed, extra fingers`) without wrapper words like `exclusions (...)`, as literal text can influence conditioning.

- **GPU Performance & Tuning Tip:** On your GTX 1650 SUPER, `20` steps at `512 × 512` renders in just a few seconds. If images look over-contrasted, keep `cfg` between `5.5` and `7.0` using `dpmpp_2m` with `karras`.

- **Workflow Save Tip:** Save your canvas graph via ComfyUI's workflow menu (e.g., as `sd15_realistic_vision_v51_gpu_512.json`) so you can reload it without re-wiring nodes.

## Output Location

Generated images are displayed on the **Save Image** node upon completion and saved locally under:
`E:\localAI\ComfyUI\output`

## Quick Start After Restart (Daily Launch)

Whenever you restart your PC or open a new terminal window, you do not need to re-clone or reinstall anything. Run these commands in PowerShell:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
Set-Location -Path "E:\localAI\ComfyUI"
.\.venv\Scripts\Activate.ps1
python main.py --enable-manager
```

- **Wait for Startup:** Keep the PowerShell window open while ComfyUI initializes and prints `To see the GUI go to: http://127.0.0.1:8188`.

- **Open the Web UI:** Visit `http://127.0.0.1:8188` in your browser.

- **Load Your Saved Workflow:** Open the workflow sidebar/menu in ComfyUI and select `sd15_realistic_vision_v51_gpu_512` (or load `sd15_realistic_vision_v51_gpu_512.json`) to restore all nodes and connections immediately.

- **Stop ComfyUI When Done:** Press `Ctrl + C` inside the PowerShell window to cleanly shut down the local server.
