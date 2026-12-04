<div align="center">

<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/title-dark.svg">
    <img src="assets/title.svg" alt="PaperGym" width="320">
  </picture>
</h1>

### Rubric-Centered Evolution for Research-Plan Generation

</div>

<p align="center">
Yuhan Wang, Zhengxi Lu, Yuchen Yan, Kaitao Song, Wenqi Zhang, Weiming Lu, Jun Xiao, Yueting Zhuang, Yongliang Shen
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2608.31119"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-2608.31119-b31b1b?style=flat-square"></a>
  <a href="https://zjureal.com/PaperGym/"><img alt="Project Page" src="https://img.shields.io/badge/Project-Page-C9532C?style=flat-square"></a>
  <a href="https://huggingface.co/papers/2608.31119"><img alt="Hugging Face Paper" src="https://img.shields.io/badge/🤗%20Paper-2608.31119-FFD21E?style=flat-square"></a>
  <a href="https://huggingface.co/CabbageWyh/PaperGym-Model"><img alt="Hugging Face Model" src="https://img.shields.io/badge/🤗%20Model-PaperGym--Model-FFD21E?style=flat-square"></a>
  <a href="https://huggingface.co/datasets/CabbageWyh/PaperGym-Data"><img alt="Hugging Face Dataset" src="https://img.shields.io/badge/🤗%20Dataset-PaperGym--20k-FFD21E?style=flat-square"></a>
</p>

<p align="center">
  <img src="assets/hero.jpg" alt="PaperGym: a research paper is split into a Question card (from its goal and background) and a separate Rubric clipboard (from its method and experiments); a coach robot holding the rubric guides a student robot writing a research plan, then a referee robot scores the student's plan against the rubric" width="100%">
</p>

## 🔥 Overview

PaperGym couples a **data-generation** pipeline that turns each paper into a low-leakage training environment with a **two-stage training** scheme that uses the extracted rubrics twice: first as privileged context for a rubric-conditioned self-distillation teacher, then as the reward for GRPO — a *teach–explore* paradigm. Our highlights are listed below,

- **3.7%** criterion leakage — roughly **3–9× lower** than existing rubric-based benchmarks (12%–34%).
- **20,000** instances in **PaperGym-20k** across five domains, with held-out **PaperGym-Innov / PaperGym-Design** test sets.
- **+5.6 / +5.0 / +4.8** average gains over base models across five benchmarks for Qwen3-1.7B / 4B / 8B — beating SFT, either training stage alone, and the reversed ordering.
- **73.48** on ResearchQA with fine-tuned Qwen3-8B, surpassing the much larger Kimi K2.6 (73.19).
- **58.1%** win rate in three-way blind comparisons on ResearchPlanGen-ML, vs. 28.2% for a RubricHub-trained baseline.

<p align="center">
  <img src="docs/images/framework.png" width="880" alt="PaperGym framework">
</p>


## 📦 Released Resources

|       Type       | Description                                                  | Link                                                         |
| :--------------: | :----------------------------------------------------------- | :----------------------------------------------------------- |
|   🧠 **Model**    | Fine-tuned models produced via **OPSD / GRPO** training      | [![PaperGym-Model](https://img.shields.io/badge/Model-PaperGym--Model-orange?style=flat&logo=huggingface&logoColor=white)](https://huggingface.co/CabbageWyh/PaperGym-Model) |
|   📚 **Corpus**   | **PaperGym-20k** — 20,000 training instances across five domains | [![PaperGym-Data](https://img.shields.io/badge/Dataset-PaperGym--20k-green?style=flat&logo=huggingface&logoColor=white)](https://huggingface.co/datasets/CabbageWyh/PaperGym-Data) |
| 🎯 **Benchmarks** | Held-out test sets **PaperGym-Innov** (methodological innovation) & **PaperGym-Design** (experimental design), also on Hugging Face | [![PaperGym-Data](https://img.shields.io/badge/Dataset-PaperGym--20k-green?style=flat&logo=huggingface&logoColor=white)](https://huggingface.co/datasets/CabbageWyh/PaperGym-Data)<br>`test/PaperGym/data/innov.parquet` · `test/PaperGym/data/design.parquet` |
|    💻 **Code**    | Complete pipeline: data generation, **OPSD / GRPO** training, and the evaluation suite | This repository                                              |


## 📢 News

- **`2026-08-29`**: Released the PaperGym pipeline, the **PaperGym-20k** corpus, the **PaperGym-Innov / PaperGym-Design** benchmarks, and the fine-tuned models on [Hugging Face](https://huggingface.co/CabbageWyh/PaperGym-Model). Paper: [arXiv](https://arxiv.org/abs/2608.31119) · [Hugging Face Papers](https://huggingface.co/papers/2608.31119).

## 📊 Results

<p align="center">
  <img src="docs/images/table.png" width="700" alt="Main results across model scales and training strategies">
</p>


<p align="center">
  <img src="docs/images/leakage.png" width="600" alt="Criterion leakage: PaperGym-20k 3.73%, PaperGym-Innov 4.71%, PaperGym-Design 4.97%, HealthBench 11.90%, RubricHub Science 17.39%, ResearchQA 19.22%, ResearchPlanGen-ML 31.29%, ResearchPlanGen-ArXiv 34.10%">
</p>


See the [paper](https://arxiv.org/abs/2608.31119) ([Hugging Face Papers](https://huggingface.co/papers/2608.31119)) and the [project page](https://zjureal.com/PaperGym/) for complete experiments, ablations, and analysis.

## 🗂️ Repository Structure

```
PaperGym/
├── data_generation/          # Build the corpus from arXiv papers
│   ├── get_paper.py          #   batch-download paper TeX sources
│   ├── query_category.py     #   query arXiv categories via API
│   ├── process_paper/        #   merge / extract / section the LaTeX
│   └── problem_generation/   #   synthesize questions, answers, rubrics
├── opsd/                     # Stage 1 · rubric-conditioned OPSD (TRL)
│   ├── sft_train.py · opsd_train*.py
│   ├── opsd_trainer*.py      #   JSD loss, vLLM sync, EMA / fixed teacher
│   ├── data_collator*.py     #   student–teacher input pairs
│   └── scripts/              #   1B / 4B / 8B launch scripts
├── grpo/                     # Stage 2 · GRPO with rubric-as-reward (verl)
│   ├── reward_fn/            #   offline rubric scoring functions
│   ├── scripts/              #   training launch script
│   └── data/                 #   train / val sets (Parquet)
├── docs/                     # Project page (deploy via GitHub Pages)
│   ├── index.html            #   project homepage
│   └── images/               #   page figures
└── test/                     # Evaluation & analysis
    ├── PaperGym/             #   in-domain Innov / Design evaluation
    ├── ResearchQA/ · ResearchPlanGen/ · RubricHub/   # external benchmarks
    ├── compare/              #   blind two- / three-way win-rate comparison
    ├── data_leakage/         #   criterion-leakage detection
    ├── entropy/              #   response uncertainty (Shannon entropy)
    ├── rubric_rate/          #   Method vs. Experiment rubric analysis
    └── stability/            #   scorer-consistency analysis
```

## 🚀 Quick Start

Model, dataset, and API paths are placeholders in the launch scripts — replace them per your environment before running. Configure scoring APIs via `.env` (see [`.env.example`](.env.example)).

```bash
# 1. (Optional) build data from arXiv papers
python data_generation/get_paper.py
python data_generation/problem_generation/solve_dataset.py

# 2. Stage 1 — rubric-conditioned OPSD
bash opsd/scripts/run_opsd_8b.sh

# 3. Stage 2 — GRPO with rubric-as-reward
bash grpo/scripts/grpo_1b_offline.sh
```

See [opsd/README.md](opsd/README.md) and the per-module READMEs under `test/` for detailed instructions.

## 🧪 Evaluation

All benchmarks follow the same two-step workflow — **generate → score**. Model, dataset, and API paths are configurable variables in each script; replace the placeholders for your environment (remote API keys also come from `.env`, see [`.env.example`](.env.example)).

### 1 · Generate answers

Each benchmark's `run_generate_*` scripts start a **local vLLM** service (`.sh` without `_remote`) or call a **remote OpenAI-compatible API** (`*_remote.sh`), producing answer JSON files under `answer/<benchmark>/`.

```bash
bash test/PaperGym/run_generate_innov.sh                # in-domain Innov (local vLLM)
bash test/ResearchQA/run_generate_responses_remote.sh   # ResearchQA (remote API)
bash test/ResearchPlanGen/run_rubric_eval_remote.sh     # ResearchPlanGen-ML
bash test/RubricHub/run_generate_responses.sh           # RubricHub Science
```

### 2 · Score against rubrics

A judge model grades each generated response criterion-by-criterion. Configure the judge via `SCORE_BASE_URL` / `SCORE_API_KEY` / `SCORE_MODEL` in the script.

```bash
bash test/PaperGym/run_score.sh innov design     # in-domain scoring
bash test/ResearchQA/run_compute_coverage.sh     # ResearchQA coverage scoring
bash test/RubricHub/run_score_responses_batch.sh # batch rubric scoring
```

Analysis scripts (blind win-rate comparison, leakage detection, entropy, stability, rubric composition) live under `test/` — see the code and the per-module READMEs (`test/*/README_EN.md`, `test/*/README_ZH.md`).


## ⭐ Citation

If you find PaperGym useful in your research, please consider citing:

```bibtex
@misc{wang2026papergymrubriccenteredevolutionresearchplan,
      title={PaperGym: Rubric-Centered Evolution for Research-Plan Generation},
      author={Yuhan Wang and Zhengxi Lu and Yuchen Yan and Kaitao Song and Wenqi Zhang and Weiming Lu and Jun Xiao and Yueting Zhuang and Yongliang Shen},
      year={2026},
      eprint={2608.31119},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2608.31119},
}
```

## 🤝 Acknowledgements

This project builds on [verl](https://github.com/verl-project/verl), [vLLM](https://github.com/vllm-project/vllm), and [TRL](https://github.com/huggingface/trl). We thank the authors of these projects for their open-source contributions.
