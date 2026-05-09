# Fine-Tuning DeepSeek R1 (Distill Llama 8B) for Medical Chain-of-Thought Reasoning

This repository contains a Jupyter notebook walkthrough that **supervised fine-tunes** the distilled reasoning model **DeepSeek-R1-Distill-Llama-8B** on a **medical chain-of-thought (CoT)** dataset using **Unsloth**, **LoRA**, and the Hugging Face **TRL** stack. The original notebook flow targets **Kaggle Notebooks** with a **GPU** (documented as T4-class hardware).

---

## What this project does

1. **Loads** `unsloth/DeepSeek-R1-Distill-Llama-8B` in **4-bit quantization** to fit consumer / notebook GPUs.
2. **Runs baseline inference** on a sample medical question so you can compare behavior **before** fine-tuning.
3. **Loads** the English split of [FreedomIntelligence/medical-o1-reasoning-SFT](https://huggingface.co/datasets/FreedomIntelligence/medical-o1-reasoning-SFT) (by default the notebook uses the **first 500 rows** for a shorter run).
4. **Formats** each example into a single training string: instruction + question + `<think>` … `</think>` + final answer + EOS (matching DeepSeek-style reasoning tags).
5. **Attaches LoRA adapters** to attention and MLP projections and trains with **`SFTTrainer`** from `trl`.
6. **Runs inference again** on the same (and additional) medical questions to observe changes after fine-tuning.

The pedagogical goal is to show **efficient LLM fine-tuning** (quantization + LoRA + Unsloth optimizations) on a **reasoning-oriented** base model, with **Weights & Biases** logging for experiment tracking.

---

## Credits and lineage

The notebook is described as a **fork** of Abid Ali Awan’s DataCamp tutorial: [Fine-Tuning DeepSeek R1 Reasoning Model](https://www.datacamp.com/tutorial/fine-tuning-deepseek-r1-reasoning-model). This README documents the **local project** as embodied in `fine-tuning-deepseek-r1-reasoning-model-youtube.ipynb`; refer to the first markdown cell in that notebook for the exact credit text.

---

## Repository contents

| Item | Description |
|------|-------------|
| `fine-tuning-deepseek-r1-reasoning-model-youtube.ipynb` | End-to-end notebook: installs, auth, model load, dataset prep, LoRA SFT, inference, W&B. |

There is no separate `requirements.txt` in the repository; dependencies are installed inside the notebook (see below).

---

## Hardware and software expectations

- **GPU strongly recommended.** The notebook uses `.to("cuda")` and is exercised on **NVIDIA Tesla T4**–class GPUs in Kaggle metadata.
- **Python 3.10+** is a reasonable target (the saved notebook metadata references Python 3.10.12).
- **Disk and bandwidth:** the 8B model download is multi-gigabyte; ensure enough space and a stable connection.

---

## Accounts and API keys

### Hugging Face

1. Create an account at [huggingface.co](https://huggingface.co).
2. Create a token at [Hugging Face Tokens](https://huggingface.co/settings/tokens) with at least **read** access (and **write** if you push models).

### Weights & Biases (optional but used in the notebook)

1. Sign up at [wandb.ai](https://wandb.ai/site).
2. Copy an API key from [W&B settings](https://wandb.ai/settings).

### Kaggle Secrets (as written in the notebook)

On Kaggle: **Add-ons → Secrets** with names:

- `Hugging_Face_Token` — Hugging Face token  
- `wnb` — Weights & Biases API key  

The notebook retrieves them with:

```python
from kaggle_secrets import UserSecretsClient
user_secrets = UserSecretsClient()
hugging_face_token = user_secrets.get_secret("Hugging_Face_Token")
wnb_token = user_secrets.get_secret("wnb")
```

### Running outside Kaggle

Replace `UserSecretsClient` with environment variables or another secret store, for example:

```python
import os
hugging_face_token = os.environ["HF_TOKEN"]
wnb_token = os.environ.get("WANDB_API_KEY")
```

Then call `login(hugging_face_token)` and `wandb.login(key=wnb_token)` as in the notebook (skip W&B if you omit it and remove `wandb.init` / `wandb.finish` if you do not want logging).

---

## Dependencies (as used in the notebook)

Core libraries:

- **unsloth** — fast fine-tuning / inference helpers; `FastLanguageModel`, `get_peft_model`
- **torch** — training backend
- **transformers** — model and training utilities (`TrainingArguments`)
- **trl** — `SFTTrainer` for supervised fine-tuning
- **datasets** — `load_dataset` for Hugging Face Hub data
- **peft** — LoRA / PEFT integration (pulled in via the ecosystem)
- **huggingface_hub** — `login`
- **wandb** — experiment tracking

Install pattern from the notebook:

```bash
pip install unsloth
pip install --force-reinstall --no-cache-dir --no-deps git+https://github.com/unslothai/unsloth.git
```

Unsloth’s install line pins to their latest GitHub revision in the walkthrough; versions of PyTorch/CUDA must match your machine. On Kaggle this is pre-resolved in their image.

---

## Notebook workflow (section by section)

### 1. Environment setup

- Enable a **GPU accelerator** on Kaggle (the markdown suggests **GPU T4 x2** where available).
- Install Unsloth, import modules, and authenticate HF + W&B.

### 2. Load base model and tokenizer

- **Model ID:** `unsloth/DeepSeek-R1-Distill-Llama-8B`
- **max_seq_length:** `2048`
- **load_in_4bit:** `True`
- **dtype:** `None` (auto)

This combination prioritizes **VRAM efficiency** while keeping context length suitable for CoT + answer.

### 3. Prompt design

Two prompt templates appear in the notebook:

- **`prompt_style`** — for **inference** before fine-tuning: opens `<think>` and leaves the second placeholder empty so the model completes reasoning + answer.
- **`train_prompt_style`** — for **training**: fills in question, **Complex_CoT**, and **Response**, with explicit closing `</think>` so the format matches the dataset.

The model’s “thinking” is expressed inside **`<think>` … `</think>`** (DeepSeek R1 family convention in many checkpoints).

### 4. Baseline inference

- Calls `FastLanguageModel.for_inference(model)`.
- Tokenizes with the medical expert instruction wrapper, runs `model.generate` with **`max_new_tokens=1200`**, decodes and prints the segment after `### Response:`.

### 5. Dataset

- **Hub ID:** `FreedomIntelligence/medical-o1-reasoning-SFT`
- **Config / language:** `"en"`
- **Split slice (example in notebook):** `train[0:500]` — first **500** examples for a quicker demo (full train split is much larger; see the dataset card on Hugging Face).
- **Columns used:** `Question`, `Complex_CoT`, `Response`

The dataset is built for **medical reasoning SFT** (authors describe GPT-4o–generated reasoning with verification; see the dataset page for methodology).

### 6. Formatting for `SFTTrainer`

- **`formatting_prompts_func`** zips the three columns and applies `train_prompt_style.format(input, cot, output) + tokenizer.eos_token`.
- **`dataset.map(..., batched=True)`** adds a **`text`** column consumed by the trainer.

### 7. LoRA configuration

`FastLanguageModel.get_peft_model` is called with (as in the notebook):

| Setting | Value |
|--------|--------|
| `r` | 16 |
| `lora_alpha` | 16 |
| `lora_dropout` | 0 |
| `bias` | `"none"` |
| `target_modules` | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |
| `use_gradient_checkpointing` | `"unsloth"` |
| `random_state` | 3407 |
| `use_rslora` | False |
| `loftq_config` | None |

Only adapter weights are trained; the frozen 4-bit base weights keep memory bounded.

### 8. Training arguments (`TrainingArguments`)

Notable values from the notebook:

| Parameter | Value | Notes |
|-----------|--------|--------|
| `per_device_train_batch_size` | 2 | Small batch for VRAM |
| `gradient_accumulation_steps` | 4 | Effective batch scaling |
| `num_train_epochs` | 1 | One epoch |
| `max_steps` | 60 | **Caps** training early — good for demos; remove or raise for real convergence |
| `warmup_steps` | 5 | LR warmup |
| `learning_rate` | 2e-4 | Typical LoRA magnitude |
| `optim` | `adamw_8bit` | Memory-friendly optimizer |
| `fp16` / `bf16` | Based on `is_bfloat16_supported()` | Mixed precision |
| `logging_steps` | 10 | |
| `lr_scheduler_type` | `linear` | |
| `weight_decay` | 0.01 | |
| `seed` | 3407 | |
| `output_dir` | `outputs` | Checkpoints |

**Important:** `max_steps=60` and **500 samples** mean this is a **tutorial-scale** run, not necessarily a production-quality medical model.

### 9. Train, log, infer

- `trainer.train()` runs optimization.
- `wandb.finish()` ends the run.
- Post-training cells call `FastLanguageModel.for_inference(model_lora)` and repeat generation with the **same** `prompt_style` used pre-training, plus an extra question for variety.

---

## How to run

### On Kaggle (matches the notebook)

1. Create a notebook, attach **GPU**, enable **Internet**.
2. Add secrets `Hugging_Face_Token` and `wnb`.
3. Upload or copy this repository’s `.ipynb` and run cells top to bottom.

### Locally or on another cloud VM

1. Provision a CUDA-capable GPU environment compatible with Unsloth + your PyTorch build.
2. Swap **Kaggle secrets** for **environment variables** or CLI login (`huggingface-cli login`, `wandb login`).
3. Keep paths and `output_dir` writable.
4. If you hit OOM errors, lower `per_device_train_batch_size`, increase `gradient_accumulation_steps`, or reduce `max_seq_length` / dataset size.

---

## Experiment tracking

The notebook initializes W&B with project name:

`Fine-tune-DeepSeek-R1-Distill-Llama-8B on Medical COT Dataset_YouTube Walkthrough`

Logs include training loss and system metrics depending on your W&B settings. Use your own project name for a clean separation of runs.

---

## Saving and exporting the fine-tuned model

The notebook emphasizes training and inference inside the session. To **persist** adapters or a merged model:

- Use Hugging Face / PEFT conventions: e.g. `model_lora.save_pretrained("my-lora-adapters")` and `tokenizer.save_pretrained("my-lora-adapters")`, or Unsloth’s documented **merge and push** flows from their docs.
- If you only save LoRA weights, you must keep the **same base model ID** when loading for inference.

---

## Medical and safety disclaimer

This project is for **education and research** on LLM fine-tuning. **It is not a medical device** and **must not** be used for diagnosis, treatment, or clinical decision-making. Medical datasets and model outputs can be **incorrect or harmful** if trusted blindly. Always follow local regulations and professional standards for any healthcare-related use.

---

## Troubleshooting

| Symptom | Things to check |
|--------|------------------|
| CUDA OOM | Smaller batch, longer accumulation, shorter `max_seq_length`, fewer samples, ensure 4-bit load |
| `kaggle_secrets` import error | You are not on Kaggle; use env vars instead |
| Slow downloads | Hugging Face cache, mirror settings, or pre-download weights |
| W&B login failures | Key name / env var; or disable W&B for a dry run |
| Dataset trust / script datasets | Notebook uses `trust_remote_code=True`; only use datasets you trust |

---

## Extending the project

- Train on **more than 500 rows** and **remove or increase `max_steps`** for meaningful adaptation.
- Tune **LoRA rank `r`**, **alpha**, and **learning rate**; try different **instruction prompts** aligned with your domain.
- Evaluate with **held-out medical QA** or task-specific metrics rather than qualitative samples alone.
- Consider **merging LoRA into full weights** only if you need deployment without PEFT at inference time.

---

## License and third-party terms

- This repository’s **notebook** inherits tutorial / fork lineage; respect **DataCamp** and original author terms where applicable.
- **DeepSeek**, **Unsloth**, **Hugging Face**, **Meta Llama** (distill base), and the **dataset** each have their own licenses — review them before redistribution or commercial use.

For the exact license of the base model and dataset, see:

- [unsloth/DeepSeek-R1-Distill-Llama-8B](https://huggingface.co/unsloth/DeepSeek-R1-Distill-Llama-8B)  
- [FreedomIntelligence/medical-o1-reasoning-SFT](https://huggingface.co/datasets/FreedomIntelligence/medical-o1-reasoning-SFT)
