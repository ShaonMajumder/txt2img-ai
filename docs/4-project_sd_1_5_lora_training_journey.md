# Local SD 1.5 LoRA Training Journey (`<trigger>`)

This document records the end-to-end process of preparing a custom dataset, backing up baseline assets, configuring a CUDA 13 training environment on a 4 GB GTX 1650 SUPER, resolving dependency and `fp16` `NaN` loss issues, tuning learning rates, gradient clipping, bucket resolution, and optimizer settings, and evaluating the trained LoRA checkpoints in ComfyUI with `Realistic_Vision_V5.1_fp16-no-ema.safetensors`.

![Training Time](../assets/lora-training-2026-12-12_01-02.png)

---

## 1. Core Concepts: What Is LoRA, How `1,300` Comes From, and How Training & Inference Work

### What Is LoRA?
**LoRA** (**Low-Rank Adaptation**) is a parameter-efficient fine-tuning method that teaches a base diffusion model (such as Stable Diffusion 1.5) a new concept, `<subject>`, or visual style **without altering the original base model weights**.

* **Frozen base + small adapter matrices:** Instead of updating every weight in a multi-gigabyte checkpoint, LoRA keeps the base model weights frozen and trains small low-rank decomposition matrices (`lora_down` and `lora_up`) attached to target layers (such as UNet attention and linear layers). Mathematically, a frozen weight matrix $W_0$ gets a low-rank update $\Delta W = B A$ (scaled by a rank/alpha ratio), where $A$ projects down to a small rank $r$ and $B$ projects back up to the original dimension:
  $$W_{\text{effective}} = W_0 + \alpha_{\text{scale}} \cdot B A$$
* **Compact & modular:** Each saved `.safetensors` checkpoint (`<lora_prefix>*.safetensors`) is roughly **18.1 MB (18,549 KB)**, can be swapped or scaled at inference time (for example, `strength_model` from `0.55` to `1.0`), and leaves `Realistic_Vision_V5.1_fp16-no-ema.safetensors` untouched.
* **Why it fits a 4 GB GPU:** Training only lightweight adapter weights uses far less VRAM and compute than full model fine-tuning, making local SD 1.5 training possible on a GTX 1650 SUPER (4 GB VRAM).

### How the `1,300` Step Count Comes From (With 13 Images)
In `sd-scripts` (`train_network.py`), the total number of optimization steps is determined by your dataset size, repeat count, batch size, gradient accumulation, and epoch count:

* **Base dataset size:** `13` images (`img_01` through `img_13`) paired with `.txt` captions starting with the `<trigger>,` prefix.
* **Repeats per image:** `10` (from staging the dataset in folder `10_<trigger>`), meaning each of the `13` images is sampled `10` times per epoch:
  $$13 \text{ images} \times 10 \text{ repeats} = 130 \text{ samples per epoch}$$
* **Batch size & gradient accumulation:** With `batch_size = 1` and `gradient_accumulation_steps = 1`, `130` samples equal `130` optimizer steps per epoch:
  $$\frac{130 \text{ samples per epoch}}{1 \text{ batch size} \times 1 \text{ grad accum}} = 130 \text{ steps per epoch}$$
* **Total steps across 10 epochs:** Running for `10` epochs gives:
  $$130 \text{ steps per epoch} \times 10 \text{ epochs} = 1,300 \text{ total optimization steps}$$

Because `save_every_n_epochs` was set to `2`, checkpoints were saved every `260` steps (`2` epochs $\times$ `130` steps):
* Epoch 2 (step `260`): `<lora_prefix>-000002.safetensors`
* Epoch 4 (step `520`): `<lora_prefix>-000004.safetensors`
* Epoch 6 (step `780`): `<lora_prefix>-000006.safetensors`
* Epoch 8 (step `1,040`): `<lora_prefix>-000008.safetensors`
* Epoch 10 / Final (step `1,300`): `<lora_prefix>.safetensors`

### How LoRA Works During Training
Each training step follows a forward-and-backward learning loop on `cuda:0`:

1. **Sample & bucket:** `train_network.py` loads an image-caption pair from `img\10_<trigger>` into a resolution bucket (capped at `max_bucket_reso: 512`) and encodes the caption so the model associates `<trigger>,` and the descriptive tags with the visual features in the image.
2. **Encode to latent & add noise:** The image is encoded into latent space and random Gaussian noise is added according to a sampled timestep.
3. **Predict noise & compute loss:** The UNet (with LoRA adapter weights active) predicts the noise, and the training script compares the prediction against the actual noise to compute loss (`avr_loss`, shown as a running average on the console progress bar).
4. **Backpropagate & update LoRA weights:** Gradients flow back through the active LoRA parameters (with `"text_encoder_lr": 0` in this setup, keeping text-encoder base behavior unchanged) and `AdamW` updates only the LoRA weights at `learning_rate: 3e-05` (`3e-5`).
5. **Checkpoint at intervals:** Every 2 epochs, the current LoRA weights are serialized to `E:\localAI\lora_training\<project>\model` as a `.safetensors` file.

### How LoRA Works During Inference (Once the Trained `.safetensors` File Comes Out)
Once training finishes and a `.safetensors` checkpoint is placed in `E:\localAI\ComfyUI\models\loras`, it is **not** a standalone model—it acts as an on-demand weight modifier during generation:

1. **Load base model + LoRA adapter:** ComfyUI loads the frozen base checkpoint (`Realistic_Vision_V5.1_fp16-no-ema.safetensors`) and reads the trained `lora_down` and `lora_up` tensors from the selected `.safetensors` file.
2. **Scale & inject into the UNet (`MODEL`):** Using `LoraLoaderModelOnly` (or a LoRA loader node), the adapter weights are scaled by `strength_model` (for example `0.65`–`1.0`) and applied to the UNet's `MODEL` stream before `KSampler` runs. Higher strength pushes the learned concept more strongly; lower strength lets the base checkpoint's natural proportions and realism come through more freely.
3. **Guide generation with prompt & seed:** Putting `<trigger>,` at the start of the positive prompt—paired with clean descriptive tags and a negative prompt that does not conflict with the target features—guides the denoising steps in `KSampler` to reconstruct the learned visual concept while `VAE Decode` turns the final latents back into an image.
4. **Swap epochs/weights without re-training:** Because the base checkpoint remains untouched, you can switch between `-000004`, `-000006`, `-000008`, or `<lora_prefix>.safetensors` and adjust `strength_model` or `seed` in seconds to compare under- vs. over-application.

---

## 2. Project & Hardware Context

* **Goal:** Train a custom SD 1.5 LoRA (`<trigger>`) on top of `Realistic_Vision_V5.1_fp16-no-ema.safetensors` to generate new visual concepts locally.
* **GPU & Compute Stack:** NVIDIA GTX 1650 SUPER (4 GB VRAM), CUDA 13.0 runtime (`torch 2.14.1+cu130`, `cuda.is_available() == True`).
* **Workspace Paths:**
  * Agent & scripts folder: `E:\localAI\agents\txt2img-ai`
  * Base checkpoint: `E:\localAI\ComfyUI\models\checkpoints\Realistic_Vision_V5.1_fp16-no-ema.safetensors`
  * Training scripts (`sd-scripts`): `E:\localAI\sd-scripts`
  * Dedicated training virtual environment: `E:\localAI\sd-scripts\venv`
  * Training workspace (`img`, `log`, `model`): `E:\localAI\lora_training\<project>`
  * ComfyUI LoRA folder: `E:\localAI\ComfyUI\models\loras`
  * Baseline backup directory: `E:\localAI\backups\<project>_baseline_2026-12-11`

---

## 3. Step-by-Step Workflow

### Step A: Captioning & Baseline Backup
Before modifying files or starting training runs, captions were applied to the prepared training images and a snapshot of raw pairs, scripts, and workflows was saved to a dated backup folder:

Activate virtual environment
```cmd
cd /d "E:\localAI\agents\txt2img-ai"
E:\localAI\ComfyUI\.venv\Scripts\activate.bat
```
you will see `(.venv) E:\localAI\agents\txt2img-ai>` virtual environment activated

prepare the dataset
`python prepare_dataset.py`

in another terminal or directly double click to start the llm vision model inference
`E:\localAI\llm-gpu\start-vision-labeling-gpu.bat`

then in previous terminal
`caption_training_data_fast.py`

Found labels are not enough, so from online we will extract

Prompt:

```text
You are generating clean image-captioning labels for a Stable Diffusion 1.5 LoRA training dataset.
Trigger word: <trigger>
For each image I provide, output ONLY one single line in this exact comma-separated format:
<trigger>, <subject & pose>, <hair>, <clothing>, <visible features if applicable>, <lighting & background>
Rules:
Always start with: <trigger>,
Use plain, factual, comma-separated phrases on a single line per image.
Never use bullet points, numbering, markdown, quotes, or introductory/concluding commentary.
Do not guess hidden details or invent objects that are not clearly visible.
Keep each label concise (around 18 to 35 words).
If multiple images are uploaded at once, label them in order as:
 img_01.txt: <trigger>, ...
 img_02.txt: <trigger>, ...
```

Applied the prompt in an external LLM tool and obtained structured single-line captions following `<trigger>, <subject & pose>, <hair>, <clothing>, <visible features if applicable>, <lighting & background>` for `img_01.txt` through `img_13.txt`.

```text
python apply_captions.py
Wrote 13 caption files to E:\localAI\agents\txt2img-ai\training\<dataset>\prepared_raw
```

```cmd
set "BACKUP_DIR=E:\localAI\backups\<project>_baseline_2026-12-11"
mkdir "%BACKUP_DIR%\prepared_raw"
mkdir "%BACKUP_DIR%\scripts"
mkdir "%BACKUP_DIR%\workflows"

copy "E:\localAI\agents\txt2img-ai\training\<dataset>\prepared_raw\*.*" "%BACKUP_DIR%\prepared_raw\"
copy "E:\localAI\agents\txt2img-ai\*.py" "%BACKUP_DIR%\scripts\"
```

### Step B: Staging Dataset & Training Folders
The training directories were created and populated with `.png` images and matching `.txt` captions inside `10_<trigger>` (`13` base images $\times$ `10` repeats = `130` steps per epoch across `10` epochs, or `1,300` total optimization steps):

```cmd
mkdir "E:\localAI\lora_training\<project>\img\10_<trigger>"
mkdir "E:\localAI\lora_training\<project>\log"
mkdir "E:\localAI\lora_training\<project>\model"
copy "E:\localAI\agents\txt2img-ai\training\<dataset>\prepared_raw\*.png" "E:\localAI\lora_training\<project>\img\10_<trigger>\"
copy "E:\localAI\agents\txt2img-ai\training\<dataset>\prepared_raw\*.txt" "E:\localAI\lora_training\<project>\img\10_<trigger>\"
```

### Step C: Verifying CUDA & Creating the Training Virtual Environment
CUDA availability was verified in PyTorch (`2.14.1+cu130`), followed by creating an isolated virtual environment at `E:\localAI\sd-scripts\venv` and installing dependencies from `requirements_training.txt`:

```cmd
python.exe -c "import torch; print('torch:', torch.__version__, '| cuda:', torch.version.cuda, '| available:', torch.cuda.is_available())"
```
output: `torch: 2.14.1+cu130 | cuda: 13.0 | available: True`

still the env is - `(.venv) E:\localAI\agents\txt2img-ai>`
```cmd
python -m venv "E:\localAI\sd-scripts\venv"
deactivate
```
now exited from prev virtual environment

```cmd
"E:\localAI\sd-scripts\venv\Scripts\python.exe" -m pip install --upgrade pip
"E:\localAI\sd-scripts\venv\Scripts\pip.exe" install --upgrade -r "E:\localAI\agents\txt2img-ai\requirements_training.txt"

findstr /v /c:"-e ." "E:\localAI\sd-scripts\requirements.txt" > "%TEMP%\sd_reqs_no_editable.txt"
"E:\localAI\sd-scripts\venv\Scripts\pip.exe" install --upgrade --no-deps -r "%TEMP%\sd_reqs_no_editable.txt"
```

activate training venv `E:\localAI\sd-scripts\venv\Scripts\activate.bat`
`train_<project>_lora.bat`

---

## 4. Key Challenges & Fixes Along the Way

1. **Missing Packages in Training Environment (`accelerate`, `bitsandbytes`, `imagesize`):**
   * Centralizing dependencies in `requirements_training.txt` (with `--extra-index-url https://download.pytorch.org/whl/cu130` and `torch==2.14.1+cu130`) and automating installation via SHA-256 stamping in `run_<project>_lora.py` eliminated manual one-by-one `pip install` steps.
   * Adding `imagesize` resolved the dataset module import error during `train_network.py` startup.
2. **Benign Warnings vs. Real Errors:**
   * `triton not found` warnings from PyTorch's flop counter are non-fatal on Windows and do not stop training.
3. **Recurring `avr_loss=nan` During `fp16` Training & Stabilization via `mixed_precision: "no"`:**
   * **Run 1 (`learning_rate: 0.0001`, `text_encoder_lr: 0.00005`, `AdamW8bit`, `max_bucket_reso: 768`, `fp16`):** `avr_loss` hit `nan` around step 53.
   * **Run 2 (`learning_rate: 0.00005`, `text_encoder_lr: 0.000015`, `AdamW8bit`, `max_bucket_reso: 768`, `fp16`):** `avr_loss` hit `nan` earlier around step 28 (`~11.19s/it`).
   * **Run 3 (`learning_rate: 0.00003`, `text_encoder_lr: 0`, `--max_grad_norm=1.0`, `AdamW8bit`, `max_bucket_reso: 768`, `fp16`):** `avr_loss` still hit `nan` at step 23 (`~10.03s/it`), even with gradient clipping and UNet-only training.
   * **Run 4 (`v1-5-pruned-emaonly.safetensors`, `AdamW`, `max_bucket_reso: 512`, `mixed_precision: "fp16"`):** Still hit `avr_loss=nan` starting at step 1 with `WARNING NaN or Inf found in input tensor. x2num.py:13` under `torch.float16`, confirming the issue was `fp16` precision rather than the checkpoint alone.
   * **Fix & Resume (`mixed_precision: "no"`, `Realistic_Vision_V5.1_fp16-no-ema.safetensors`):**
     * **`lora_config.json`:** Updated `"mixed_precision"` from `"fp16"` to `"no"` and ran training; found `avr_loss` was finite once `v1-5-pruned-emaonly.safetensors` confirmed `avr_loss=0.11` at step 5 under `"mixed_precision": "no"`, then switched `"base_model_path"` back to `Realistic_Vision_V5.1_fp16-no-ema.safetensors`.
     * **Workspace cleanup:** Cleared `E:\localAI\lora_training\<project>\model` and `E:\localAI\lora_training\<project>\log` before launching `train_<project>_lora.bat`:
       ```cmd
       if exist "E:\localAI\lora_training\<project>\model\*" del /q "E:\localAI\lora_training\<project>\model\*.*"
       if exist "E:\localAI\lora_training\<project>\log\*" del /q "E:\localAI\lora_training\<project>\log\*.*"
       ```
     * **Result:** Completed all `1,300` steps across `10` epochs (`~4h 26m`) in `torch.float32` on `cuda:0` with finite `avr_loss` values (`~0.124` to `0.168`) and saved all five `.safetensors` checkpoints.

---

## 5. Checkpoint Testing & Next Steps in ComfyUI

* **Completed Training & Checkpoint Copy:** All five checkpoints (`<lora_prefix>-000002.safetensors`, `-000004`, `-000006`, `-000008`, and `<lora_prefix>.safetensors`) were generated in `E:\localAI\lora_training\<project>\model` and copied to `E:\localAI\ComfyUI\models\loras`.
* **ComfyUI Testing Observations:**
  * Wiring `Load LoRA` (`LoraLoaderModelOnly`) in the `MODEL` path between `CheckpointLoaderSimple` (`Realistic_Vision_V5.1_fp16-no-ema.safetensors`) and `KSampler` with a fixed seed (`42`) and `<trigger>,` at the start of the positive prompt successfully triggered the concept.
  * Higher weight (`1.00` on `<lora_prefix>.safetensors`) produced heavy full-head/covering geometry, while `0.75` on `<lora_prefix>-000008.safetensors` improved proportions while still showing secondary/headband details bundled from the small 13-image dataset.
* **Next Refinement Steps:**
  * Test additional seeds and lighter weights (`0.55`–`0.75`) across epochs `000006`, `000008`, and `<lora_prefix>.safetensors` to balance concept trigger strength against secondary artifacts.
  * Archive the best-performing `.safetensors` file once selected, or curate a cleaner/more diverse dataset if secondary details persist across seeds and weights.