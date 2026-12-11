# Fisalimage

Fisalimage is a local-first desktop application built with Tauri 2,
React, TypeScript, and a Python/FastAPI service. The current Windows build
provides a managed local API, Safetensors Model Library, Stable Diffusion 1.5
and SDXL generation through Diffusers, an optional managed ComfyUI runtime,
provider-backed Model Hub discovery and downloads, and Image-to-Image
generation. The Gallery provides generation-history browsing and image
management. Automatic engine routing is available, with a manual override in
Settings. Flux inference is not implemented.

## Current platform target

Windows 10/11 x64 is the only required and actively validated platform for the
current development phase. Linux support is a future phase; Arch Linux
compatibility is not currently a release requirement or test target. Keep
platform-specific setup isolated so Linux support can be added later without
changing the frontend or backend API.

## Architecture

- `src/`: React presentation and Zustand frontend state.
- `src-tauri/`: Tauri desktop host and Rust-managed Python process lifecycle.
- `backend/app/runtime/`: managed-runtime manifest validation and hardware diagnostics.
- `backend/app/api/`: versioned FastAPI routes.
- `backend/app/models/`: safe Safetensors metadata inspection and SQLite model
  library management.
- `backend/app/model_hub/`: Hugging Face and Civitai public API adapters,
  validator-backed resumable downloads, checksum verification, and verified
  installation.
- `backend/app/generation/`: serialized local inference worker, Diffusers
  adapter, persistent SQLite generation queue and job history, and PNG gallery
  output.
- `backend/tests/`: focused API contract and local-origin tests.

The backend binds only to `127.0.0.1` on an available port selected at startup.
The desktop host owns the Python child process, records its output under the
application log directory, and requests an authenticated shutdown when the
desktop application exits. Only the desktop development and production origins
are allowed by the API's CORS configuration.

- `GET /api/v1/health` and `GET /api/v1/status` expose the local service
  contract.
- `POST /api/v1/shutdown` requires a random per-launch token passed only from
  the desktop host to its child process.
- `GET /api/v1/models` lists local model metadata with search, type and
  architecture filters, and import-date/name/size sorting.
- `POST /api/v1/models/import` validates and imports a local Safetensors file.
- `PATCH /api/v1/models/{id}/architecture` stores a user-confirmed SD 1.5
  classification keyed by file hash, so removal and re-import preserve it.
- `POST /api/v1/models/{id}/load` and `/unload` manage one compatible checkpoint
  at a time; `GET /api/v1/models/runtime` reports its runtime state.
- `DELETE /api/v1/models/{id}` removes only the library record; it preserves
  both the selected original and the managed copy. The separate
  `DELETE /api/v1/models/{id}/from-disk` action deletes only the verified file
  inside managed model storage and preserves the original source file.
- `GET /api/v1/generation/system` reports CUDA availability, PyTorch
  allocated/reserved memory, separate system-wide `nvidia-smi` metrics,
  active generation state, and independent pipeline/loaded-model state.
- `POST /api/v1/generation/jobs` starts an SD 1.5 generation job with optional
  LoRA IDs and individual weights.
- `GET /api/v1/generation/jobs/{id}` reports status/progress, and
  `POST /api/v1/generation/jobs/{id}/cancel` requests step-boundary
  cancellation.
- `GET /api/v1/generation/queue` lists persisted queue entries;
  `POST /api/v1/generation/queue/jobs` adds a job,
  `POST /api/v1/generation/queue/start` and `/pause` control processing,
  `PATCH /api/v1/generation/queue/order` reorders pending jobs, and per-job
  `cancel`, `retry`, and `DELETE` actions manage queue entries.
- `GET /api/v1/generation/history` lists recent persisted jobs; completed PNGs
  are served at `/api/v1/generation/jobs/{id}/image`.
- `DELETE /api/v1/generation/history/{id}` removes terminal-job metadata only;
  it never deletes the PNG.
- `DELETE /api/v1/generation/history/{id}/image` deletes the PNG after explicit
  user confirmation while preserving the generation-history record.
- `GET /api/v1/hub/search` and `/api/v1/hub/{provider}/{model_id}` expose
  provider search and model details.
- `POST /api/v1/hub/downloads` queues a provider file download. The download
  manager reports progress and supports pause, Range-based resume, cancel, and
  retry. Successful Safetensors files are validated and registered in the
  Model Library with provider attribution.
- `GET` and `PATCH /api/v1/hub/settings/storage` read or update permanent and
  temporary storage paths.
- `POST /api/v1/hub/settings/storage/migration-preview` checks space and total
  size; `/migrate` starts a cancellable, chunked copy/verification operation.
  Migration progress is journaled with model-path updates; interrupted copies
  are recovered without changing model paths or deleting source files.

The Model Library uses the native Windows file picker and copies valid
`.safetensors` files into its configured model directory. By default, the
database (`database\model-library.sqlite3`) and model storage (`models\`) are
under Tauri's per-user app-data directory. The Model Hub and Settings pages let
users select any accessible local folder, including other drives. The selected
paths and model metadata persist in SQLite. Changing the permanent path affects
new imports only; the explicit migration action previews size and space, copies
files in bounded chunks, verifies hashes, and updates database paths only after
the destination bytes have been reread and verified and the entire migration
succeeds. The journal and model-path changes commit atomically. Original files
are preserved. Temporary
downloads are disabled until the user explicitly selects a staging directory,
so large downloads do not silently use the system drive.
`FISALIA_MODEL_STORAGE_DIR` is used as the initial path on first startup;
afterward the persistent in-app setting is authoritative. `FISALIA_APP_DATA_DIR`
can override the app-data directory used by the backend (normally managed by
Tauri).

Packaged Windows builds keep application data in a `data` directory beside the
installed executable when that folder is writable. Database, models, Gallery,
managed Python runtime, and temporary runtime files stay under that root
(`app-data`, `runtime`, and `temp`). If the install folder is not writable, the
app falls back to its per-user Windows data directory. Set `FISALIA_DATA_DIR`
to choose a data root explicitly. Existing `portable-data` folders and the
`FISALIA_PORTABLE_DATA_DIR` override remain recognized for compatibility.

Safetensors headers are inspected as bounded JSON; tensor data is neither
deserialized nor loaded into memory. The manager rejects malformed or
unidentified model types. Architecture metadata and tensor signatures produce
an inferred classification, not a confirmation. SD 1.x tensor signatures are
not sufficient to distinguish SD 1.4 from SD 1.5; the library reports an
unverified family, and unknown or legacy classifications require explicit
user confirmation before generation. User confirmations are associated with
the file hash and survive removal and re-import. The native picker accepts
multiple Safetensors files; each is validated and imported independently.
Import is limited to 100 GiB per file. Removing a model from the library
unregisters its database row without deleting either file.

## Model Hub

The Model Hub uses the documented public APIs:

- [Hugging Face Hub API](https://huggingface.co/docs/hub/api), including
  `/api/models` search and model-detail endpoints.
- [Civitai Site API](https://developer.civitai.com/site.md), including
  `/api/v1/models` and model detail endpoints.

Provider search, popularity, preview, license, creator, file/version, and tag
fields are shown where the provider exposes them. Provider tags are explicitly
marked as provider-supplied. Categories are application-generated discovery
labels based on available tags and description; they are not safety guarantees
or creator-supplied taxonomy. A provider API may omit information, filter
results by region, or rate-limit requests. Downloads are limited to listed
Safetensors files, verified against provider SHA-256 checksums when supplied,
then safely inspected and registered. Unknown architectures stay unknown;
download availability does not imply inference support. Current checkpoint
compatibility covers SD 1.5 and SDXL; support for add-on models such as LoRAs
and VAEs depends on the selected architecture and inference engine.

Public search and model details do not require credentials. For gated Hugging
Face files, set `HF_TOKEN` or `HUGGING_FACE_HUB_TOKEN` before starting the
desktop application. Configure a Civitai API key in **Settings → Civitai
authentication**. On Windows, the key is stored in Windows Credential Manager;
it is never returned to the frontend after saving. An existing
`CIVITAI_API_KEY` environment value is used only when no key is saved in
Credential Manager. Settings can update or clear the saved key and test it
against Civitai's authenticated `GET /api/v1/me` endpoint. Search and model
details remain public requests; the key is sent in an `Authorization: Bearer`
header for `/me` and Civitai downloads that may require authentication. It is
never added to a URL. Download redirects are restricted to HTTPS and the
authorization header is removed when the host changes. Follow each provider's
terms, licenses, and rate limits.

Downloads stream to disk in bounded chunks; the complete model file is never
loaded into RAM. Jobs, partial paths, ETags, and Last-Modified validators are
persisted in `database\model-hub.sqlite3`. Safe resumes use `Range` and
`If-Range`; partial files without a checksum or validator restart from zero.
An ignored Range response (HTTP 200) replaces the partial file, while invalid
206 responses and 416 responses restart from the beginning. A provider checksum mismatch,
unavailable disk, malformed Safetensors header, duplicate content, or failed
registration prevents installation. If no provider checksum is available, the
file receives structural Safetensors validation but not an authenticity
verification. Provider metadata and source links are retained on the library
entry.

## Stable Diffusion 1.5 generation

Generation accepts a selected, registered `.safetensors` checkpoint identified
as Stable Diffusion 1.5, plus zero or more verified SD 1.5 LoRAs. Checkpoints
and LoRAs must already be in the Model Library; the application does not
download model weights during inference. Switching the active model unloads the
previous pipeline before loading the newly selected checkpoint. Each inference
load receives the selected library record's managed file path; no checkpoint
ID or filename is assumed. Text prompts, settings, job history, and generated
PNG files stay local. The gallery defaults to the
Tauri app-data `gallery\` directory and can be changed with
`FISALIA_GALLERY_DIR`. Generation history is stored separately in
`database\generation-history.sqlite3`.

Import LoRAs as `.safetensors` entries through Model Library and filter by
type. Safetensors metadata can infer SD 1.5; otherwise the architecture remains
unknown until the user explicitly confirms it. Confirmation should only be
used when the LoRA source/base architecture is trusted; unknown, SDXL, Flux,
and missing LoRAs are not passed to the inference engine. Generate supports
multiple LoRAs with independent weights (default `0.8`, range `0.0`–`2.0`).
With Diffusers, adapters are applied to the active SD 1.5 pipeline and unloaded
after each image so their weights cannot leak into subsequent jobs. With
ComfyUI, LoRAs are loaded through the ComfyUI workflow. A failed load or
application fails the generation rather than silently generating without the
requested LoRAs. The backend requirements include PEFT, which Diffusers uses
for adapter loading and unloading.

Queue jobs persist each selected LoRA ID and weight. Their history additionally
stores immutable LoRA name and SHA-256 snapshots, so Gallery and queue history
remain readable after a library entry is removed. Retrying preserves the
original IDs and weights; if a referenced LoRA is no longer registered or its
file is missing, validation fails explicitly rather than substituting another
model. The Model Library displays each imported file's SHA-256 and preserves
the file when its library entry is removed.

The Windows NVIDIA setup uses the CUDA 12.8 PyTorch wheel, which supports
Blackwell GPUs such as the RTX 5060. PyTorch is a large dependency (the wheel
is several gigabytes); it is installed explicitly, and no model checkpoint is
downloaded by setup:

```powershell
.\.venv\Scripts\python -m pip install --index-url https://download.pytorch.org/whl/cu128 "torch==2.11.0+cu128"
.\.venv\Scripts\python -m pip install -r backend\requirements-dev.txt
```

Diffusers needs the standard SD 1.5 pipeline configuration and CLIP tokenizer
files in addition to the local checkpoint. If these support files are missing,
Fisalimage asks whether to download them. The download contains configuration
and tokenizer files only; it does not download or replace model checkpoints.
Files are stored under `app-data\huggingface` beside the installation data and
are fetched only after the user agrees. Existing users are prompted again after
an app update if the files are still missing. Inference itself remains local-only.
For a manually supplied local configuration directory, set
`FISALIA_SD15_CONFIG_DIR`; the following optional command fetches only
configuration/tokenizer text files, not model weights:

```powershell
hf download stable-diffusion-v1-5/stable-diffusion-v1-5 --include model_index.json "*.json" "*.txt" "*.model" --local-dir "$env:LOCALAPPDATA\Fisalia\ImageStudio\sd15-config"
$env:FISALIA_SD15_CONFIG_DIR = "$env:LOCALAPPDATA\Fisalia\ImageStudio\sd15-config"
```

CUDA inference uses FP16, Accelerate model CPU offload, VAE slicing, and
PyTorch scaled-dot-product attention where supported. VAE tiling is enabled
for dimensions of 768 pixels or larger. Available VRAM is checked before
starting; because desktop applications share GPU memory, some resolutions can
still fail with a visible out-of-memory message. Width and height are limited
to 256–1280 pixels and must be multiples of 8. Resolutions above 1024 pixels
may exceed 8 GB of VRAM. The scheduler choices are
DPM++ 2M, Euler, Euler A, and DDIM.

Progress is polled from the local API at each denoising step. Cancellation
raises at a step boundary; it cannot interrupt a CUDA kernel or checkpoint
loading already in progress.

### Image-to-Image

Choose **Image-to-Image** in Generate, then choose or drop a PNG, JPEG, or WebP
input onto the desktop app window. The application validates and copies the image into managed input storage;
the original source file is left in place. The preview includes the original
dimensions. The queued job stores an asset ID, SHA-256, and those dimensions,
then rechecks the managed image before generation so a missing or changed input
fails explicitly. The input is center-cropped as needed to match the requested
aspect ratio and resized on CPU to the requested output dimensions before it
reaches Diffusers.

Image-to-Image uses a dedicated Diffusers pipeline for the selected
architecture: `StableDiffusionImg2ImgPipeline` for SD 1.5 and
`StableDiffusionXLImg2ImgPipeline` for SDXL. Prompts, negative prompts,
scheduler, seed, steps, CFG, batch size, compatible LoRAs, and external VAE are
preserved. Denoising strength ranges from 0.0 to 1.0. Lower values generally
preserve more of the input; higher values permit larger visual changes. It
does not guarantee exact preservation. SDXL uses the selected balanced or
low-VRAM profile and the requested output resolution.

Queue and history retain the input asset reference, hash, dimensions,
architecture, checkpoint, and denoising value. Gallery distinguishes
Image-to-Image jobs and shows the input thumbnail and metadata alongside the
generated output. Input files are retained in managed app storage for queued
jobs and history.
Image-to-Image also provides **Keep very close** and **Subtle changes** presets.
They add prompt guidance to preserve the input's subject, composition, palette,
style, and texture, set a lower denoising strength, and size output to match the
source aspect ratio. Aspect ratio and long-edge resolution can be selected for
both Text-to-Image and Image-to-Image without typing width and height; output
dimensions are rounded to multiples of eight for the diffusion pipeline.

The desktop Model Library exposes explicit checkpoint load/unload controls and
supports switching between compatible registered checkpoints. The Generate
view separately reports the selected model, loaded pipeline, GPU availability,
and active generation state; these lifecycle fields are refreshed from the
backend. It distinguishes PyTorch-allocated/reserved VRAM from system-wide
memory/utilization reported by `nvidia-smi`.

The Gallery page displays persisted thumbnails and prompts, supports search,
date/model filters and sorting, and opens full-size image details. It can show
the image location in Windows Explorer and delete an image after confirmation
without deleting its history entry. Missing image files are reported in place.
Batch generations are run sequentially as individual images to limit VRAM use;
the base seed increments for each image. All batch images are available in
Gallery details and are removed together only after explicit image deletion.

The Queue page persists pending jobs and their selected model IDs and settings
in SQLite. It processes one GPU job at a time through the same inference
runtime. Queue processing starts paused after every backend restart; pending
jobs remain available, while an interrupted active job is marked failed and
requires explicit retry. Each pending job is atomically marked active in
SQLite before worker submission, so interrupted work is not mistaken for a
still-pending job. Retry creates a new job and preserves the failed entry and
its history. Removing terminal jobs from the queue does not remove generation
history or image files. Batch sizes are bounded to 1–4 and estimated durations
are shown only after at least three matching completed runs.

Generate, Model Library, Model Hub, Gallery, Queue, Settings, and Image Tools
are functional sidebar pages. Image Tools can inspect image dimensions, format,
and file size, then resize and export a local PNG, JPEG, or WebP copy. Image
processing runs in the desktop webview; the selected original file is not
modified. Image-to-Image generation remains available from Generate.
Generate includes editable Anime, fantasy RPG (Genshin-inspired), and
photorealistic prompt templates. Applying one fills positive and negative
prompts and starter generation settings; users can change every field manually.

## Prerequisites

- Node.js 20.19+ and npm.
- Rust stable.
- Python 3.11+ with `venv` support.
- Windows 10/11 x64.
- Microsoft C++ Build Tools and WebView2 Runtime.

Use the Windows Python launcher to create a project-local environment. In
development mode, the desktop launcher prefers `.venv\Scripts\python.exe` and
can use `FISALIA_PYTHON` when a different Windows interpreter is required:

```powershell
py -m venv .venv
.\.venv\Scripts\python -m pip install --index-url https://download.pytorch.org/whl/cu128 "torch==2.11.0+cu128"
.\.venv\Scripts\python -m pip install -r backend\requirements-dev.txt
npm ci
npm run tauri dev
```

On Windows, `run.bat` is the source-development launcher. It runs `npm ci`
automatically on the first launch and selects the managed Python runtime flow;
if that runtime is missing, the app asks before downloading it. New source
data uses the ignored `data\` folder. An existing `portable-data\` folder is
kept in use to avoid moving or duplicating existing models and runtime files.
Models and LoRAs are never bundled or downloaded automatically: import them in
Model Library or choose them from Model Hub after startup. A source checkout
still requires Node.js 20.19+, Rust stable, and Microsoft C++ Build Tools to
compile the desktop shell. This script is not a standalone end-user launcher;
providing that requires a packaged desktop release.

The selected interpreter must have the packages in
`backend\requirements.txt` installed. Install the CUDA PyTorch wheel before
the requirements file as shown above to ensure a CUDA-capable build is used.

Development mode retains its repository environment and interpreter override.
Installed mode reads the versioned runtime under the installation's `data\`
folder when writable (otherwise under the per-user Windows data directory),
validates it, and never falls back to a globally installed Python. Milestone
9.1 discovery and diagnostics are complete. Milestone 9.2 adds explicit
managed-runtime provisioning for Windows x64.

In Settings, the Runtime diagnostics panel can download the official CPython
3.14.10 x64 distribution, create an isolated venv, install the pinned
CUDA-enabled PyTorch 2.11.0 wheel and exact dependency lock, validate the
runtime manifest and CUDA hardware, and atomically activate the new version.
Provisioning preserves the current active runtime until the replacement passes
health validation. Cancelled or interrupted installations remain incomplete and
are never activated. Temporary runtime downloads stay in the same application
data root.

The desktop first-run prompt offers managed-runtime provisioning when the
installed runtime is missing. The `run.bat` source launcher opts into this
managed runtime under `data\runtime` (or an existing legacy
`portable-data\runtime`); ordinary `npm run tauri dev`
continues to use the repository `.venv` or the configured development Python.
The runtime is downloaded only after the user chooses Install. NSIS packaging
and a standalone end-user release are not included in this source repository.

The Windows runtime dependency lock is recorded in
`backend\runtime-lock.json`. The Settings page exposes structured diagnostics
for runtime integrity, Python/dependency versions, PyTorch/CUDA, NVIDIA GPU and
driver, a small CUDA allocation test, VRAM and system memory. Development
diagnostics do not require a runtime manifest; installed diagnostics require
manifest schema 1 and the exact application lock.

### Windows desktop packages

Run `npm run tauri build` on Windows to produce an NSIS setup executable and an
MSI installer under `src-tauri\target\release\bundle\`. NSIS is the suggested
default for most users; MSI is available for managed deployments. The bundle
includes the FastAPI source and runtime lock, but never includes Python/PyTorch,
checkpoints, LoRAs, Gallery images, or local databases. The user downloads the
managed runtime after accepting the first-run prompt and chooses models in the
app.

Tauri does not provide a native portable Windows target. A portable ZIP must
include the release executable, its `_up_\backend\` resources, and a writable
`portable-data\` directory beside the executable. The app stores runtime and
user data there when that directory exists. Portable users also need the
Microsoft WebView2 Runtime available on Windows.

### Textual Inversion / Embeddings

SD 1.5 Textual Inversion embeddings can be imported as `.safetensors` files
through Model Library. Supported imports must contain a recognizable embedding
tensor structure and a verified SD 1.5 architecture. Trigger tokens are read
from embedding metadata such as `ss_learned_words`, `trained_words`, `trigger`,
or `trigger_token`. Embeddings without trigger metadata are shown as ambiguous
and are not usable until the trigger is confirmed.

Users can select multiple embeddings on Generate and type their trigger tokens
directly in positive or negative prompts. Embeddings are loaded with Diffusers
`load_textual_inversion` and unloaded with `unload_textual_inversion`; they are
not represented as LoRA adapters. The active pipeline and its tokenizer/text
encoder are restored after each generation.

Queued jobs snapshot embedding ID, name, SHA-256, enabled state, trigger
tokens, and the exact prompt text. Missing or modified embedding files fail the
job explicitly. Unknown, ambiguous, SDXL, Flux, checkpoint, LoRA, and VAE files
are not silently treated as usable SD 1.5 embeddings.

### External VAE support

Stable Diffusion 1.5 generation supports Automatic VAE selection and external
Safetensors VAEs imported through Model Library. Automatic preserves the
checkpoint VAE. External VAE IDs and hashes are snapshotted with queued jobs,
and modified or missing VAE files fail the job explicitly instead of silently
falling back. Removing a VAE entry preserves the original imported file.

### Stable Diffusion XL

SDXL checkpoints are detected and loaded through a separate
`StableDiffusionXLPipeline`. The existing SD1.5 pipeline remains unchanged.

- `balanced` mode uses model CPU offload, attention slicing, VAE slicing,
  and VAE tiling.
- `low_vram` mode uses sequential CPU offload for stricter 8 GB GPU memory use.
- Native resolution guidance defaults SDXL selection to `1024×1024`.
- SDXL LoRAs and VAEs must be registered for the SDXL architecture.
- SD1.5 LoRAs, VAEs, and embeddings are not reused by SDXL.
- SDXL textual inversion is not implemented in this milestone.
- Real SDXL GPU validation remains blocked until a suitable checkpoint is
  available locally.

### Optional ComfyUI inference engine

On Windows x64, Settings can install the pinned ComfyUI NVIDIA portable runtime
under the application's data directory. The runtime is optional and is
downloaded only after the user starts installation. It shares the registered
checkpoint, LoRA, and VAE files; it does not duplicate model weights. Its
managed API binds to loopback and the application starts it on demand for
inference.

In **Settings > Inference & Engines**, Automatic routing selects ComfyUI for
registered SD 1.5 checkpoints when the runtime is installed, and Diffusers for
SDXL or when ComfyUI is unavailable. Users can turn automatic routing off and
select Diffusers or ComfyUI manually. Textual-inversion embeddings use
Diffusers because the ComfyUI adapter does not currently implement them.
ComfyUI currently accepts registered SD 1.5 and SDXL checkpoint models whose
architecture has been inferred or explicitly confirmed in Model Library.
Other model families and custom ComfyUI workflows are not supported by this
adapter. This is an inference adapter for the app's fixed workflow, not a
general-purpose ComfyUI workflow editor.

## Checks

```powershell
npm run build
.\.venv\Scripts\python -m pytest backend\tests
cargo check --manifest-path src-tauri\Cargo.toml
cargo fmt --manifest-path src-tauri\Cargo.toml -- --check
```

The frontend's connection indicator and CUDA status reflect the running local
backend and detected device. Generation is not available until a compatible
local checkpoint and its required runtime/support files are available. Provider
search/detail integration was exercised against the live public Hugging Face
and Civitai APIs; prior milestone validation also used a real Civitai model
download and RTX 5060 desktop inference. Current download recovery tests use
mocked provider responses plus a local HTTP server for real Range/If-Range
requests; provider-specific pause/resume across a full live transfer is not
claimed. Migration recovery tests use real local files and SQLite with a
simulated interrupted journal. Windows NSIS/MSI package generation is
configured; code signing and release hosting are not configured.
Generation queue and batch execution tests use a fake inference engine; real
RTX 5060 execution through the Queue desktop page remains a separate
hardware-validation step.

## License and security

Fisalimage's original project code is licensed under the GNU General Public
License, version 3 or (at your option) any later version. See [LICENSE](LICENSE)
for the complete license text and [COPYRIGHT_AND_COPYLEFT.md](COPYRIGHT_AND_COPYLEFT.md)
for scope and third-party material notes. Security issues should be reported
privately as described in [SECURITY.md](SECURITY.md). Contributions are covered
by [CONTRIBUTING.md](CONTRIBUTING.md).
