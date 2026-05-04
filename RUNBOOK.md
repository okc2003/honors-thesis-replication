# Runbook

This repository contains supporting code and replication materials for the honors thesis:

**Recursive AI Training and the Homogenization of Discourse**

The original experiment was run in a Linux/bash environment with an NVIDIA RTX 3090 GPU. Some code and data were later organized from Windows, but generation and fine-tuning were performed from the Linux project environment.

This repository is not a fully self-contained reproduction package. Large generated corpora, model weights, LoRA adapters, full training runs, and full processed SFT datasets are omitted due to file size and licensing constraints. The repository documents the research pipeline and supports partial replication.

---

## 1. Environment

The original experiment used:

- Python
- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- PEFT
- TRL
- bitsandbytes
- accelerate
- PyYAML
- NumPy
- pandas
- R / RStudio / Quarto for analysis

Core Python packages include:

```text
torch
transformers
datasets
peft
trl
bitsandbytes
accelerate
pyyaml
numpy
pandas
```

Core R packages vary by analysis file, but include text-analysis, topic-modeling, and plotting tools such as:

```text
stm
quanteda
dplyr
stringr
ggplot2
plotly
topicmodels
```

Exact package versions may vary from the original machine environment.

---

## 2. Repository Structure

```text
configs/
  pipeline1/
    generation/
    train/
  pipeline2/
    generation/
    train/

scripts/
  pipeline1/
    data/
    gen/
    train/
  pipeline2/
    data/
    gen/
    train/

analysis/
  r/

data/
  prompts/
  sample_outputs/

docs/
```

### Folder descriptions

- `configs/pipeline1/`: Generation and QLoRA configuration files for the Critical Theory Pipeline.
- `configs/pipeline2/`: Generation and QLoRA configuration files for the Internet Pipeline.
- `scripts/pipeline1/`: Python scripts for prompt preparation, generation, SFT construction, cleaning, fine-tuning, and loss plotting.
- `scripts/pipeline2/`: Python scripts for OSCAR sampling, prompt preparation, generation, SFT construction, cleaning, trimming, fine-tuning, and loss plotting.
- `analysis/r/`: R and Quarto files used for MSTTR, Self-BLEU, STM/topic-modeling analysis, and figure generation.
- `data/prompts/`: Prompt exports or small prompt files, when included.
- `data/sample_outputs/`: Selected generated-output examples, when included.
- `docs/`: Additional documentation and notes.

---

## 3. Pipeline Overview

The project uses two recursive AI training pipelines.

### Pipeline 1: Critical Theory Pipeline

Pipeline 1 uses 100 critical theory research questions. In each generation, Mistral-7B produces five outputs per question, for a total of 500 outputs per generation.

The generated outputs from one generation are converted into supervised fine-tuning data and used to fine-tune the model for the next generation. This process is repeated through Generation 5.

### Pipeline 2: Internet Pipeline

Pipeline 2 uses 1,019 prompts derived from web-crawled text samples. In each generation, Mistral-7B produces one output per prompt, for a total of 1,019 outputs per generation.

Like Pipeline 1, each generation’s outputs are converted into supervised fine-tuning data and used to fine-tune the model for the next generation.

---

## 4. General Recursive Training Procedure

The general process for each pipeline is:

```text
1. Prepare prompts.
2. Generate outputs with the current model.
3. Convert generated outputs into SFT data.
4. Fine-tune the model with QLoRA.
5. Use the new LoRA-adapted model to generate the next generation.
6. Repeat through Generation 5.
7. Analyze generated outputs using discourse analysis, MSTTR, Self-BLEU, and topic modeling.
```

---

# Pipeline 1: Critical Theory Pipeline

## 5. Prompt Preparation

Prompt-preparation scripts are located in:

```text
scripts/pipeline1/data/
```

Relevant files include:

```text
prepare_questions.py
```

The processed prompt file in the original project was stored as a parquet file and used by the generation configuration files.

Example command structure:

```bash
python scripts/pipeline1/data/prepare_questions.py \
  --input-csv data/raw/CTRQ_Repo.csv \
  --out-dir data/processed
```

The exact raw prompt source file is not included in this clean repository unless separately provided.

---

## 6. Generation

Generation scripts are located in:

```text
scripts/pipeline1/gen/
```

Relevant file:

```text
generate_essays.py
```

Generation configuration files are located in:

```text
configs/pipeline1/generation/
```

Example command structure for Generation 0:

```bash
python scripts/pipeline1/gen/generate_essays.py \
  --config configs/pipeline1/generation/essay-gen.g0-2000.yaml
```

Later generations use their corresponding generation configuration files:

```bash
python scripts/pipeline1/gen/generate_essays.py \
  --config configs/pipeline1/generation/essay-gen.g1.yaml

python scripts/pipeline1/gen/generate_essays.py \
  --config configs/pipeline1/generation/essay-gen.g2.yaml

python scripts/pipeline1/gen/generate_essays.py \
  --config configs/pipeline1/generation/essay-gen.g3.yaml

python scripts/pipeline1/gen/generate_essays.py \
  --config configs/pipeline1/generation/essay-gen.g4.yaml

python scripts/pipeline1/gen/generate_essays.py \
  --config configs/pipeline1/generation/essay-gen.g5.yaml
```

For generations after Generation 0, the relevant LoRA adapter must be supplied according to the generation script’s command-line interface and configuration expectations.

---

## 7. SFT Dataset Construction

SFT-building scripts are located in:

```text
scripts/pipeline1/data/
```

Relevant file:

```text
build_sft.py
```

Example command structure:

```bash
python scripts/pipeline1/data/build_sft.py \
  --runs outputs/generation/<GENERATION_RUN_FOLDER>/essays.jsonl \
  --outdir data/processed/sft
```

The SFT construction script converts generated outputs into instruction-output training examples.

---

## 8. SFT Cleaning

Cleaning scripts are located in:

```text
scripts/pipeline1/data/
```

Relevant file:

```text
clean_sft_outputs.py
```

Example command structure:

```bash
python scripts/pipeline1/data/clean_sft_outputs.py
```

This step removes prompt echoes, preambles, and other artifacts from SFT outputs before fine-tuning.

---

## 9. QLoRA Fine-Tuning

Fine-tuning scripts are located in:

```text
scripts/pipeline1/train/
```

Relevant file:

```text
finetune_qlora.py
```

Training configuration files are located in:

```text
configs/pipeline1/train/
```

Example command structure:

```bash
python scripts/pipeline1/train/finetune_qlora.py \
  --config configs/pipeline1/train/qlora_mistral_7b.yaml
```

The fine-tuning script saves:

```text
adapter files
tokenizer snapshot
metrics.json
provenance.json
trainer logs
```

Full run folders and adapter files are omitted from the clean repository.

---

## 10. Loss Plotting

Loss plotting scripts are located in:

```text
scripts/pipeline1/train/
```

Relevant file:

```text
plot_loss.py
```

Example command structure from the original project:

```bash
python scripts/pipeline1/train/plot_loss.py
```

The script reads training-state logs from the local `runs/` directory and writes a loss plot. Because full run folders are omitted from this repository, this script requires local training artifacts to run.

---

# Pipeline 2: Internet Pipeline

## 11. OSCAR Sampling and Prompt Preparation

Pipeline 2 begins with web-crawled text samples from Register OSCAR / OSCAR-derived data.

Relevant scripts are located in:

```text
scripts/pipeline2/data/
```

Important files include:

```text
sample_register_oscar.py
sample_fictionish_register_oscar.py
prepare_questions_repo_xlsx.py
prepare_questions.py
```

Example command structure for sampling Register OSCAR:

```bash
python scripts/pipeline2/data/sample_register_oscar.py \
  --out-csv data/raw/register_oscar_samples.csv \
  --quota-json '{"IN":400,"HI":150,"ID":150,"IP":100,"NA":100,"OP":100}' \
  --max-scan 250000 \
  --min-chars 900 \
  --strictness high \
  --seed 42
```

The final Pipeline 2 prompt set contains 1,019 prompts. In the original workflow, prompts were derived from sampled web text and processed into a parquet prompt file used by the generation configuration.

---

## 12. Pipeline 2 Generation

Generation scripts are located in:

```text
scripts/pipeline2/gen/
```

Relevant files include:

```text
generate_essays.py
generate_essays_repo_v2.py
```

Pipeline 2 primarily used the repository-v2 generation script/configuration.

Generation configuration files are located in:

```text
configs/pipeline2/generation/
```

Example command structure:

```bash
python scripts/pipeline2/gen/generate_essays_repo_v2.py \
  --config configs/pipeline2/generation/essay-gen.repo-v2.yaml
```

Generation-specific configuration files are also included:

```text
essay-gen.g0-2000.yaml
essay-gen.g1.yaml
essay-gen.g2.yaml
essay-gen.g3.yaml
essay-gen.g4.yaml
essay-gen.g5.yaml
```

As with Pipeline 1, later generations require the corresponding LoRA adapter from the previous fine-tuning step.

---

## 13. Pipeline 2 SFT Dataset Construction

Relevant scripts are located in:

```text
scripts/pipeline2/data/
```

Relevant file:

```text
build_sft.py
```

Example command structure:

```bash
python scripts/pipeline2/data/build_sft.py \
  --runs outputs/generation/<GENERATION_RUN_FOLDER>/essays.jsonl \
  --outdir data/processed/sft
```

---

## 14. Pipeline 2 SFT Cleaning

Relevant file:

```text
clean_sft_outputs.py
```

Example command structure:

```bash
python scripts/pipeline2/data/clean_sft_outputs.py
```

This step removes prompt echoes, preambles, and formatting artifacts before fine-tuning.

---

## 15. Pipeline 2 QLoRA Fine-Tuning

Fine-tuning scripts are located in:

```text
scripts/pipeline2/train/
```

Relevant file:

```text
finetune_qlora.py
```

Training configuration files are located in:

```text
configs/pipeline2/train/
```

Example command structure:

```bash
python scripts/pipeline2/train/finetune_qlora.py \
  --config configs/pipeline2/train/qlora_mistral_7b.yaml
```

In the original local archive, some Pipeline 2 fine-tuning run folders were mislabeled with repeated `g0` run tags. The actual sequence can be reconstructed from timestamps, generation folders, and provenance files.

---

## 16. Pipeline 2 Trimming

Pipeline 2 trimmed outputs are central to the thesis analysis.

Relevant file:

```text
scripts/pipeline2/data/trim_pipeline2_essays.py
```

Example command structure:

```bash
python scripts/pipeline2/data/trim_pipeline2_essays.py
```

This script trims supplemental sections and other appendages from generated outputs. The trimmed corpus is used for core-text MSTTR, Self-BLEU, and topic-modeling analyses.

---

# Analysis

## 17. R and Quarto Analysis

Analysis files are located in:

```text
analysis/r/
```

These files include analysis for:

```text
MSTTR
Self-BLEU
untrimmed output analysis
trimmed output analysis
STM/topic modeling
figure generation
```

The thesis uses a Structural Topic Model (STM), an extension of LDA-style topic modeling that allows topic prevalence to be modeled with document metadata such as generation number.

Analysis files may assume the local presence of output folders that are not included in this clean repository. To rerun them, restore the omitted output folders or adjust file paths to point to local copies of the generated corpora.

---

## 18. Data and Output Notes

The clean repository omits the following large artifacts:

```text
full generated corpora
full output folders
full processed SFT datasets
training run folders
LoRA adapter weights
model weights
cache folders
logs
```

These omissions are intentional. The goal of this repository is to provide a readable account of the code and configuration used in the thesis, not to host all intermediate artifacts.

---

## 19. Known Notes and Caveats

- Pipeline 1 contains 500 outputs per generation.
- Pipeline 2 contains 1,019 outputs per generation.
- Some local folder names in the original project contain spelling inconsistencies, such as `indiivduals`.
- Pipeline 2 run folders may be mislabeled because the run tag was not updated during some fine-tuning runs.
- Some analysis files were originally stored inside output folders and may contain relative paths that assume the original folder structure.
- Full replication requires access to Mistral-7B-Instruct, a CUDA-capable GPU, sufficient storage, and the omitted generated-output/training artifacts.

---

## 20. AI Use Disclosure

ChatGPT was used for coding assistance, debugging, citation formatting, conceptual clarification, and prose revision. All research design, analysis, interpretation, and final written content are my own responsibility.