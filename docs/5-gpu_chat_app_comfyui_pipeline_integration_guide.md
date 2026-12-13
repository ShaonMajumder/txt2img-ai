# GPU Chat UI for `txt2img-ai` (Bat Launcher Guide)

This guide explains how to launch the `txt2img-ai` text-based chat interface using the Windows `.bat` launcher on your GPU machine (`DESKTOP-B17NF50` — GTX 1650 SUPER 4 GB VRAM, Ryzen 5 3600, 32 GB RAM), connecting to ComfyUI on port `8188` and serving the chat UI on port `8083`.

---

## Project Layout (`E:\localAI\agents\txt2img-ai\chat_ui_txt2ing`)

Ensure the chat UI directory contains your launcher script, exported API workflow, and app files:

```text
E:\localAI\agents\txt2img-ai\chat_ui_txt2ing\
├── start_txt2img_chat.bat   # Starts ComfyUI (if needed) + FastAPI Chat UI on port 8083
├── app.py                   # FastAPI + WebSocket relay to ComfyUI
├── workflow_api_sd15_realistic_vision_v51_cpu_512.json        # Exported from ComfyUI via File -> Export (API)
├── chat-ui-requirements.txt # Python dependencies for the chat app
└── static\
    └── index.html           # Minimalist chat UI with live latent preview & final output
```

---

## Firewall Rule (TCP Port `8083`)

Your Windows Defender Firewall rule for inbound LAN access on TCP port `8083` (`Private` network profile) is configured with:

```powershell
New-NetFirewallRule -DisplayName "Allow TCP Port 8083" -Direction Inbound -Action Allow -Protocol TCP -LocalPort 8083 -Profile Private
```

---

## How to Run with the `.bat` Script

1. Export your working ComfyUI graph via **File $\rightarrow$ Export (API)** and save it as `E:\localAI\agents\txt2img-ai\chat_ui_txt2ing\workflow_api_sd15_realistic_vision_v51_cpu_512.json`.
2. Start ComfyUI with LAN listening and live latent previews enabled (from `E:\localAI\ComfyUI` with `.venv` active):
   ```powershell
   E:
   cd localAI\ComfyUI\
   .\.venv\Scripts\Activate.ps1
   python main.py --listen 0.0.0.0 --port 8188 --preview-method latent2rgb --enable-manager
   ```
3. Run or double-click **`start_txt2img_chat.bat`** (which detects that port `8188` is already listening and launches the FastAPI Chat UI on port `8083`):
   ```bat
   E:\localAI\agents\txt2img-ai\chat_ui_txt2ing\start_txt2img_chat.bat
   ```
4. Open **`http://127.0.0.1:8083`** locally, or **`http://<gpu-pc-ip>:8083`** from another device on your Private network.
5. Enter a **Positive** prompt (and optional **Avoid / Negative** prompt) to stream live latent denoising previews step by step until the final VAE-decoded image appears.

---

## UI Changes & Optimizations (Stage 5 Studio Interface)

The web studio interface (`chat_ui_txt2ing/static/index.html`) was updated and tuned for clear progress reporting, viewport fit, and smooth gallery/preset workflows:

- **Non-Overflowing Progress & Status Header (`.status-line`):** Configured `.m-status` with `min-width: 0; flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;` alongside a non-shrinking `.pct-label` (`white-space: nowrap; flex-shrink: 0;`) and `title` tooltips so long workflow/step messages truncate cleanly without pushing or clipping the percentage counter (`0%`–`100%`).

- **Viewport-Fitted Output & Action Controls:** Capped `.preview-frame` and its image height (`max-height: clamp(210px, 33vh, 290px); width: 100%;`) with `object-fit: contain` for final outputs (`Final Output`) and tightened `.run-card`, `main`, and `footer` spacing so the completed image and result action buttons (`♥ Love`, `Use Exact Seed`, `Download PNG`) stay visible inside the workspace without excessive scrolling.

- **Gallery, Favorites & Expanded Modal Navigation:** Added right-sidebar **Gallery** and **♥ Favorites** tabs (backed by `/api/favorites` SQLite persistence), compact grid toggle (`Hide Details` / `Show Details`), preset loading (`Load Preset`), and an expanded modal viewer supporting `←` / `→` arrow navigation and `Esc` to close.

- **Persistent Composer & Seed Controls:** Added `localStorage` state persistence for prompt, negative prompt, selected workflow, steps, CFG, and `Randomize` / `Exact` seed mode, plus click-to-zoom lightbox viewing.

---

## Iterative Parameter Optimization Journey: Reaching `CFG 5.5` & Seed-Locking Workflow

To achieve consistent, photorealistic outputs on `Realistic_Vision_V5.1` without over-saturated contrast or unpredictable composition shifts, the studio workflow evolved around a two-phase tuning strategy:

### 1. Why We Settled on `CFG 5.5`
* **Baseline Over-Conditioning (`CFG 8.0` $\rightarrow$ `6.0`):** Starting at ComfyUI's default `CFG 8.0` forced aggressive prompt adherence, which often introduced harsh contrast, oversaturated skin tones, and visual artifacts on Realistic Vision V5.1. Lowering to `6.0` softened transitions noticeably.
* **Sweet Spot at `CFG 5.5`:** Stepping down further to `CFG 5.5` (paired with `20` steps) gave the denoiser enough creative breathing room to render natural skin texture, realistic eye reflections, and balanced lighting without washing out prompt details.

### 2. Two-Phase Seed Strategy: Explore (`Randomize`) $\rightarrow$ Lock (`Exact`)
Changing both the random noise seed and generation parameters at the same time makes it impossible to tell whether an improvement came from your parameter tweak or simply a luckier starting noise pattern. The Studio UI directly supports a disciplined two-step workflow:

1. **Discovery Phase (`Seed: Randomize`):**
   * Keep the seed selector on **Randomize** (`randomize_seed: true`, sending `seed: -1`) while iterating on your core positive and negative prompts.
   * Each generation explores a fresh initial latent noise distribution until a strong pose, framing, and facial structure emerge.
2. **Isolation & Optimization Phase (`Use Exact Seed` / `Seed: Exact`):**
   * Once a promising composition appears, click **`Use Exact Seed (<seed>)`** on the result card (or **`Load Preset`** from **♥ Favorites**).
   * The UI automatically switches the seed selector to **Exact** and locks that specific integer seed into the composer.
   * With the starting latent noise held constant, you can cleanly isolate and optimize individual variables—such as fine-tuning **CFG** (`5.5`), adjusting **Steps**, switching **Workflow** JSONs (e.g., comparing base inference vs. `FaceDetailer` or LoRA-enabled graphs), or refining prompt keywords—while observing the exact impact on the same subject.