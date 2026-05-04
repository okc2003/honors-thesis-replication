\# Recursive AI Training and the Homogenization of Discourse



This repository contains supporting code and replication materials for my honors thesis, \*Recursive Artificial Intelligence Training and the Homogenization of Discourse\*.



The project studies how recursive AI training affects the form, topic structure, and style of LLM-generated texts across generations. It uses Mistral-7B-Instruct, QLoRA fine-tuning, two prompt pipelines, and discourse analysis informed by Critical Discourse Analysis.



\## Repository contents



\- `configs/pipeline1/`: Generation and QLoRA configuration files for the Critical Theory Pipeline.

\- `configs/pipeline2/`: Generation and QLoRA configuration files for the Internet Pipeline.

\- `scripts/pipeline1/`: Python scripts for prompt preparation, generation, SFT construction, cleaning, fine-tuning, and loss plotting.

\- `scripts/pipeline2/`: Python scripts for OSCAR sampling, prompt preparation, generation, SFT construction, cleaning, trimming, fine-tuning, and loss plotting.

\- `analysis/r/`: R and Quarto analysis files used to compute metrics and create thesis figures.

\- `data/prompts/`: Prompt files or prompt exports, when included.

\- `data/sample\_outputs/`: Selected generated-output examples, when included.

\- `docs/`: Additional documentation and notes.



\## Data availability



Large generated corpora, full run folders, model weights, LoRA adapters, and full processed SFT datasets are not included due to file size and licensing constraints. The repository is intended to document the research pipeline and support partial replication.



\## Pipelines



\### Pipeline 1: Critical Theory Pipeline



The first pipeline uses 100 critical theory research questions. In each generation, the model produces five outputs per question, for a total of 500 outputs per generation.



\### Pipeline 2: Internet Pipeline



The second pipeline uses 1,019 prompts derived from web-crawled text samples. In each generation, the model produces one output per prompt, for a total of 1,019 outputs per generation.



\## AI use disclosure



ChatGPT was used for coding assistance, debugging, citation formatting, conceptual clarification, and prose revision. All research design, analysis, interpretation, and final written content are my own responsibility.

