# Journey to Adding `FaceDetailer` in ComfyUI

## Overview & Context

This document records the practical steps and troubleshooting path taken to bring **`FaceDetailer`** into your local ComfyUI workflow (`Realistic_Vision_V5.1_fp16-no-ema.safetensors` on Windows at `E:\localAI\ComfyUI`) in order to improve facial detail and skin realism in portrait generations without distorting the rest of the image. It captures the transition from your earlier `sd15_realistic_vision_v51_cpu_512.json` workflow to your final GPU workflow, **`sd15_realistic_vision_v51_gpu_facedetailer.json`**.

## Step-by-Step Journey

### 1. Why `FaceDetailer` Was Needed

* **Small face pixel budget in full/portrait shots:** Even when increasing canvas height to `768` (`512 × 768`), the face occupies only a small portion of the latent space in a single pass, making fine facial features and natural skin texture harder to resolve than body/clothing regions.
* **Targeted refinement:** Instead of upscaling the entire frame or rewriting the whole image, `FaceDetailer` crops the detected face region, refines it with a low-denoise pass, and blends it back into the output.

### 2. Finding Manager & Installing `ComfyUI-Impact-Pack`

* **Navigating the ComfyUI interface:** In the ComfyUI UI (`http://127.0.0.1:8188`), clicking the top-left **ComfyUI (`C`)** menu opens options including **Extensions** -> **Nodes Manager** (whereas searching directly in the left **Nodes** sidebar only searches already-installed nodes).
* **Installing Impact Pack:** Inside **Nodes Manager**, searching for `ComfyUI Impact Pack` and clicking **Install** extracted the pack into `E:\localAI\ComfyUI\custom_nodes\comfyui-impact-pack`, installed its Python dependencies (`segment-anything`, `scikit-image`, `piexif`, `opencv-python-headless`, `dill`, `matplotlib`), and ran `install.py` (including downloading `sam_vit_b_01ec64.pth` into `E:\localAI\ComfyUI\models\sams`).
* **Restarting & refreshing:** After installation, ComfyUI was restarted and the browser refreshed (`Ctrl + F5`) so the newly registered nodes appeared under `ImpactPack` -> `Simple` -> `FaceDetailer`.

### 3. Wiring `FaceDetailer` & Resolving the `bbox_detector` Requirement

* **Disconnecting the direct `VAE Decode` $\rightarrow$ `Save Image` wire:** Before routing through `FaceDetailer`, disconnect the blue **`IMAGE`** link running directly from **VAE Decode** to **Save Image**'s **`images`** input so **Save Image** receives the refined face-detailer output instead of the unrefined decoded image.
* **Placing `FaceDetailer` in the graph:** `FaceDetailer` was placed between **VAE Decode** and **Save Image**, connecting image, model/conditioning, and detector inputs.
* **Addressing the missing `bbox_detector` error:** Workflow validation flagged a missing required connection on `FaceDetailer - bbox_detector`. Because `UltralyticsDetectorProvider` lives in **`ComfyUI Impact Subpack`**, searching `Ultralytics` in **Nodes Manager** surfaced **ComfyUI Impact Subpack** to install and restart ComfyUI.
* **Selecting a detector model:** Selecting `bbox/face_yolov8m.pt` on `UltralyticsDetectorProvider` and wiring `BBOX_DETECTOR` into `FaceDetailer - bbox_detector` resolved the validation error.

### 4. Tuning `FaceDetailer` & Hardware Notes

* **Final detailer settings in `sd15_realistic_vision_v51_gpu_facedetailer.json`:** `guide_size` at `512`, `max_size` at `1024`, `steps` at `12`, `cfg` at `6`, `sampler_name` set to `dpmpp_2m`, `scheduler` set to `karras`, and `denoise` set to `0.3` for subtle face refinement while keeping sampling times fast.
* **VRAM & CPU considerations:**
  * On the **GTX 1650 SUPER (4 GB VRAM)** with `32 GB` system RAM, launch with `--lowvram --enable-manager` if detector/detailer passes trigger out-of-memory errors.
  * On **CPU mode**, keep pass counts and resolutions modest to avoid timeouts or heavy RAM paging.

## Final Workflow Connection Details (`sd15_realistic_vision_v51_gpu_facedetailer.json`)

### Nodes Present

* **Node `1` (`CheckpointLoaderSimple`):** `Realistic_Vision_V5.1_fp16-no-ema.safetensors`
* **Node `4` (`EmptyLatentImage`):** `width: 512`, `height: 768`, `batch_size: 1`
* **Node `2` (`CLIPTextEncode` — Positive):** Connected to `CLIP` (`link 2`)
* **Node `3` (`CLIPTextEncode` — Negative):** Connected to `CLIP` (`link 4`)
* **Node `5` (`KSampler`):** `steps: 20`, `cfg: 8`, `sampler_name: euler`, `scheduler: simple`, `denoise: 1`, `control_after_generate: randomize`
* **Node `6` (`VAEDecode`):** Decodes `KSampler` latents using checkpoint `VAE`
* **Node `10` (`UltralyticsDetectorProvider`):** `model_name: bbox/face_yolov8m.pt`
* **Node `9` (`FaceDetailer`):** `guide_size: 512`, `max_size: 1024`, `steps: 12`, `cfg: 6`, `sampler_name: dpmpp_2m`, `scheduler: karras`, `denoise: 0.3`, `feather: 5`, `noise_mask: true`, `force_inpaint: true`, `control_after_generate: randomize`
* **Node `7` (`SaveImage`):** `filename_prefix: ComfyUI`

### Exact Wire / Link Map (`from_node` $\rightarrow$ `to_node`)

* **Link `1` (`MODEL`):** Node `1` (`CheckpointLoaderSimple`, slot `0`) $\rightarrow$ Node `5` (`KSampler`, slot `0` `model`)
* **Link `2` (`CLIP`):** Node `1` (`CheckpointLoaderSimple`, slot `1`) $\rightarrow$ Node `2` (`CLIPTextEncode` Positive, slot `0` `clip`)
* **Link `4` (`CLIP`):** Node `1` (`CheckpointLoaderSimple`, slot `1`) $\rightarrow$ Node `3` (`CLIPTextEncode` Negative, slot `0` `clip`)
* **Link `3` (`VAE`):** Node `1` (`CheckpointLoaderSimple`, slot `2`) $\rightarrow$ Node `6` (`VAEDecode`, slot `1` `vae`)
* **Link `6` (`LATENT`):** Node `4` (`EmptyLatentImage`, slot `0`) $\rightarrow$ Node `5` (`KSampler`, slot `3` `latent_image`)
* **Link `9` (`CONDITIONING`):** Node `2` (`CLIPTextEncode` Positive, slot `0`) $\rightarrow$ Node `5` (`KSampler`, slot `1` `positive`)
* **Link `10` (`CONDITIONING`):** Node `3` (`CLIPTextEncode` Negative, slot `0`) $\rightarrow$ Node `5` (`KSampler`, slot `2` `negative`)
* **Link `11` (`LATENT`):** Node `5` (`KSampler`, slot `0`) $\rightarrow$ Node `6` (`VAEDecode`, slot `0` `samples`)
* **Link `13` (`IMAGE`):** Node `6` (`VAEDecode`, slot `0`) $\rightarrow$ Node `9` (`FaceDetailer`, slot `0` `image`)
* **Link `16` (`MODEL`):** Node `1` (`CheckpointLoaderSimple`, slot `0`) $\rightarrow$ Node `9` (`FaceDetailer`, slot `1` `model`)
* **Link `17` (`CLIP`):** Node `1` (`CheckpointLoaderSimple`, slot `1`) $\rightarrow$ Node `9` (`FaceDetailer`, slot `2` `clip`)
* **Link `18` (`VAE`):** Node `1` (`CheckpointLoaderSimple`, slot `2`) $\rightarrow$ Node `9` (`FaceDetailer`, slot `3` `vae`)
* **Link `14` (`CONDITIONING`):** Node `2` (`CLIPTextEncode` Positive, slot `0`) $\rightarrow$ Node `9` (`FaceDetailer`, slot `4` `positive`)
* **Link `15` (`CONDITIONING`):** Node `3` (`CLIPTextEncode` Negative, slot `0`) $\rightarrow$ Node `9` (`FaceDetailer`, slot `5` `negative`)
* **Link `19` (`BBOX_DETECTOR`):** Node `10` (`UltralyticsDetectorProvider`, slot `0`) $\rightarrow$ Node `9` (`FaceDetailer`, slot `6` `bbox_detector`)
* **Link `12` (`IMAGE`):** Node `9` (`FaceDetailer`, slot `0`) $\rightarrow$ Node `7` (`SaveImage`, slot `0` `images`)