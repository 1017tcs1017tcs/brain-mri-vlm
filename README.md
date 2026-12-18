# HPML Final Project: Profile-Driven Inference Optimization of SmolVLM for Brain MRI Classification

**Course:** COMS 6998 High Performance Machine Learning, Columbia University
**Semester:** Fall 2026
**Instructor:** Dr. Kaoutar El Maghraoui

---

## Team Information

- **Team ID:** Team 32
- **Members**
  - Ai Hsiao (ah4617, GitHub: @ivyhsiao): Data preparation and baseline training
  - Owen Shi (as8254, GitHub: @oowenn): Image resizing
  - Trung Kien Giang (tg3049, GitHub: @Krysteral): Label scoring and combined model
  - Chengshun Tan (ct3013, GitHub: @1017tcs1017tcs): Quantization and ResNet-18 experiments

### Contribution Statements

- **Ai Hsiao:** Prepared the MRI splits using image similarity and available patient IDs to limit overlap (`mri_vlm/data/finalize.py`). For the baseline, fine-tuned SmolVLM with LoRA using `mri_vlm/training/train_lora.py`.
- **Owen Shi:** Tested whether reducing the longest edge from 2,048 to 1,024 pixels would cut preprocessing time. Used `mri_vlm/experiments/image_size/run.py` to compare latency and validation macro-F1 with greedy decoding held fixed.
- **Trung Kien Giang:** Used each label’s distinct first token to score the four choices directly (`mri_vlm/inference/label_scoring.py`). For the final model, Kien combined label scoring with 1,024-pixel inputs (`experiments/12-combined/config.json`).
- **Chengshun Tan:** Compared INT8 and NF4 with FP16 for memory, latency and validation macro-F1 (`experiments/10-quantization/config.json`). Also trained and timed the ResNet-18 reference using `run.py` and `benchmark.py` in `mri_vlm/experiments/resnet18/`.

## Submission Links

| Item | Link |
| --- | --- |
| GitHub repository | https://github.com/1017tcs1017tcs/brain-mri-vlm |
| Experiment-tracking dashboard | https://forge.coreweave.com/wandb/coms6998-team32-fall2026/brain-mri-vlm-results |
| Final report | `deliverables/Team32_HPML_Final_Report.pdf` |
| Presentation | `deliverables/Team32_HPML_Final_Presentation.pptx` |

---

## 1. Problem Statement

SmolVLM assigns each brain MRI one label from four choices — glioma, meningioma, pituitary tumor or no tumor. CPU image preparation took most of the time per batch, limiting how many images the system could process per second. We aimed to reduce inference latency or peak GPU memory while limiting the drop in macro-F1 to 0.02.

---

## 2. Model and Setup

- **Model:** `HuggingFaceTB/SmolVLM-500M-Instruct`, revision `753c175`, 500M parameters
- **Framework:** PyTorch 2.9.1, Transformers 4.57.1, PEFT 0.17.1, bitsandbytes 0.48.2
- **Dataset:** [Brain Tumor MRI Dataset v2][data], 7,200 source images, CC BY 4.0
- **Changes from the upstream implementation:**
  - Rank-16 LoRA on the language decoder for 3 epochs
  - Frozen vision encoder and connector
  - Adapters merged for FP16 inference
  - INT8 and NF4 quantization experiments
- **Hardware:** 1× NVIDIA RTX A6000 48GB, 4 CPU threads, Linux, Python 3.11.18, CUDA 12.6

---

## 3. Baseline, Bottleneck and Optimizations

- **Baseline:** The merged FP16 model used a 2,048-pixel longest edge and greedy generation. It started with mean **1,424.63 ms** per batch.
- **Bottleneck:** In a separate [PyTorch Profiler study](experiments/07-stage-profile/summary.json), CPU preprocessing accounted for **74.2%** of batch time. 

| Hypothesis | Optimization | Predicted effect | Measured effect |
| --- | --- | --- | --- |
| A smaller image requires fewer tiles. | Reduce the longest edge to 1,024 pixels and keep greedy generation. | Less CPU preprocessing and vision encoding time | 478.85 ms per batch, 2.98× faster than baseline |
| Each class has a distinct first token. | Score those tokens directly at 1,024 pixels. | Skip subsequent decoding steps | 413.50 ms per batch, 1.16× faster than resizing alone |
| Lower precision reduces weight storage. | Test INT8 and NF4 at 2,048 pixels with greedy generation. | Lower peak GPU memory | Only NF4 reduced the peak. Both were slower than their FP16 control. |

---

## 4. Results Summary

| Metric | FP16 baseline | FP16 optimized | Change |
| --- | ---: | ---: | ---: |
| Mean batch latency | 1,424.63 ms | 413.50 ms | −71.0% |
| Median batch latency | 1,425.87 ms | 412.80 ms | −71.0% |
| Throughput | 2.81 images/s | 9.67 images/s | 3.45× |
| Peak allocated GPU memory | 2.776 GiB | 1.504 GiB | −45.8% |
| Validation macro-F1 | 0.8563 | 0.8591 | +0.0028 |
| Test macro-F1 | 0.7972 | 0.7831 | −0.0141 |

**Measurement method.** On the same GPU, we ran 3 seeds, rotated the order, and replayed the same 10 warm-up and 50 timed validation batches of four images. We synchronized CUDA before reading cached files and after parsing labels.

---

## 5. Repository Structure

```text
.
├── README.md
├── LICENSE
├── requirements.txt   Pinned cluster environment
├── requirements/      Package versions for individual environments
├── configs/           Run selection and dataset split counts
├── scripts/           Reproduction entry point
├── src/               Table and figure generation
├── mri_vlm/           Data preparation, training, inference and verification
├── experiments/       Job launchers, configs, traces, timings and predictions
└── deliverables/      Submission files
```

---

## 6. How to Reproduce

### 6.1 Environment

```bash
git clone https://github.com/1017tcs1017tcs/brain-mri-vlm.git
cd brain-mri-vlm

export MRI_WORK="/insomnia001/depts/edu/users/$USER"
module load anaconda/2023.09
source "$(conda info --base)/etc/profile.d/conda.sh"
conda create -y -p "$MRI_WORK/envs/smolmri" python=3.11.18 pip
conda activate "$MRI_WORK/envs/smolmri"
python -m pip install -r requirements.txt
mkdir -p logs
```

**Requirements:** Insomnia Slurm, Python 3.11.18, CUDA 12.6, and one NVIDIA RTX A6000 (48 GB) per job.

### 6.2 Data

Download the [Brain Tumor MRI Dataset v2][data] (CC BY 4.0) and restore the [frozen split manifests][manifests] and [merged FP16 checkpoint][weights]. The W&B artifacts require team access. Run the W&B CLI in a separate environment.

```bash
wandb login --host https://api.forge.coreweave.com
wandb artifact get coms6998-team32-fall2026/brain-mri-vlm/brain-mri-manifests:v2 \
  --root data/prepared-v3-conservative-patients
wandb artifact get coms6998-team32-fall2026/brain-mri-vlm/lora-finetune-13927137-checkpoints:v0 \
  --root checkpoints/lora-finetune/13927137
```

<details>
<summary>Cache the source images and pinned base model</summary>

Run in the benchmark environment on a compute node with network access.

```bash
export HF_HOME="$MRI_WORK/cache/huggingface"
export KAGGLEHUB_CACHE="$MRI_WORK/cache/kaggle"

python - <<'PYTHON'
from pathlib import Path

import kagglehub
from huggingface_hub import snapshot_download

source = Path(kagglehub.dataset_download(
    "masoudnickparvar/brain-tumor-mri-dataset/versions/2"
)).resolve()
Path("logs/source-root.txt").write_text(f"{source}\n")
snapshot_download(
    "HuggingFaceTB/SmolVLM-500M-Instruct",
    revision="753c1752602b5e739af7a7fa6947a635051897a3",
    allow_patterns=["*.json", "*.txt", "*.safetensors"],
)
PYTHON
```

</details>

### 6.3 Baseline and Optimized Runs

```bash
cd "$(git rev-parse --show-toplevel)"
sbatch experiments/12-combined/run.sbatch
sbatch experiments/10-quantization/run.sbatch
```

### 6.4 Evaluation

```bash
python -m mri_vlm.experiments.comparison.verify \
  --run-dir experiments/12-combined/runs/14397905
python -m mri_vlm.experiments.final_evaluation.verify \
  --run-dir experiments/13-final-evaluation/runs/14397907
```

### 6.5 Profiling

```bash
sbatch experiments/07-stage-profile/run.sbatch
```

Decompress `experiments/07-stage-profile/runs/13933296/traces/trace-42.json.gz` and open the JSON in [Perfetto](https://ui.perfetto.dev).

### 6.6 Quickstart: Headline Result

These commands reproduce the headline result in Section 4 from archived timings and predictions (under one second on the tested CPU with Python 3.11):

```bash
cd "$(git rev-parse --show-toplevel)"
python3 scripts/reproduce.py
```

**Checkpoints:** None required for the quickstart.

---

## 7. Experiment Tracking

- **Dashboard:** [W&B dashboard](https://forge.coreweave.com/wandb/coms6998-team32-fall2026/brain-mri-vlm-results)
- **Platform:** Weights & Biases
- **Run tags:** `step-07` (profiling), `step-10` (quantization), `step-12` (matched comparison), `step-13` (held-out test). Runs tagged `step-12` and `step-13` also carry both `baseline` and `optimized` tags.
- **Report or saved view:** [W&B report](https://forge.coreweave.com/wandb/coms6998-team32-fall2026/brain-mri-vlm-results/reports/Brain-MRI-classification-Speed-and-accuracy--VmlldzoxODQ0ODE2Ng)

---

## 8. Correctness, Trade-offs and Observations

**Correctness or quality check:** On 1,600 held-out test images, FP16 macro-F1 fell from 0.7972 to 0.7831, with zero invalid labels. The 0.0141 drop met the 0.02 limit.

**Observations**

- **Resizing:** Reducing the longest edge from 2,048 to 1,024 px produced fewer tiles and cut CPU preprocessing from 1,004.3 to 315.7 ms per batch.
- **Label scoring:** Skipping later decoding steps saved 65.35 ms per batch. At 1,024 px, direct scoring and greedy decoding agreed on all validation and test labels.
- **Trade-offs:** The combined setup delivered 3.45× throughput and used 45.8% less peak GPU memory, with a 0.0141 drop in test macro-F1.
- **What did not work:** INT8 and NF4 were slower than FP16, possibly due to conversion overhead. Both missed the 0.8363 validation macro-F1 floor, and only NF4 reduced peak GPU memory.

<img src="results/figures/stage-times.png" alt="Baseline vs. optimized stage timings" width="650">

---

## 9. AI Use Disclosure

**Did your team use any AI tool in this project?**

- [ ] No
- [x] Yes, as described below.

| Tool | Work assisted | Files or sections | Checks |
| --- | --- | --- | --- |
| ChatGPT | coding, debugging, preparing figures, LATEX, and revising prose | `mri_vlm/`, `experiments/`, `configs/`, `deliverables/`, `src/`, `README.md` | reran/validated results |

By submitting, the team confirms that the analysis, interpretations, and
conclusions are our own and that all AI assistance is disclosed above.

---

## 10. License and Citation

Released under the MIT License. See [`LICENSE`](LICENSE). The dataset, pretrained models, and third-party software retain their own licenses.

```bibtex
@misc{team322026hpml,
  title  = {Profile-Driven Inference Optimization of {SmolVLM} for Brain {MRI} Classification},
  author = {Shi, Owen and Tan, Chengshun and Hsiao, Ai and Giang, Trung Kien},
  year   = {2026},
  note   = {HPML Fall 2026 Final Project, Columbia University},
  url    = {https://github.com/1017tcs1017tcs/brain-mri-vlm}
}
```

**Contact:** open a GitHub Issue or email ct3013@columbia.edu
