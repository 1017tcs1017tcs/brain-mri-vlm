# HPML Final Project: Profile-Driven Inference Optimization of SmolVLM for Brain MRI Classification

COMS 6998 High Performance Machine Learning · Columbia University · Fall 2026 · Dr. Kaoutar El Maghraoui

**Quickstart** — Run `python3 scripts/reproduce.py` from the repo root with Python 3.11. It reproduces the **3.45× speedup** from saved measurements without a GPU, downloads or an account.

## Team Information

**Team 32**

| Member | UNI | GitHub | Main contribution |
| --- | --- | --- | --- |
| Ai Hsiao | ah4617 | `@ivyhsiao` | Data preparation and baseline training |
| Owen Shi | as8254 | `@oowenn` | Image resizing |
| Trung Kien Giang | tg3049 | `@Krysteral` | Label scoring and the combined model |
| Chengshun Tan | ct3013 | `@1017tcs1017tcs` | Quantization and ResNet-18 experiments |

### Contribution Statements

- **Ai Hsiao** prepared the MRI splits using image similarity and available patient IDs to limit overlap (`mri_vlm/data/finalize.py`). For the baseline, Ai fine-tuned SmolVLM with LoRA using `mri_vlm/training/train_lora.py`.
- **Owen Shi** tested whether reducing the longest edge from 2,048 to 1,024 pixels would cut preprocessing time. Owen used `mri_vlm/experiments/image_size/run.py` to compare latency and validation macro-F1 with greedy decoding held fixed.
- **Trung Kien Giang** used each label’s distinct first token to score the four choices directly (`mri_vlm/inference/label_scoring.py`). For the final model, Kien combined label scoring with 1,024-pixel inputs (`experiments/12-combined/config.json`).
- **Chengshun Tan** compared INT8 and NF4 with FP16 for memory, latency and validation macro-F1 (`experiments/10-quantization/config.json`). Chengshun also trained and timed the ResNet-18 reference using `run.py` and `benchmark.py` in `mri_vlm/experiments/resnet18/`.

## Submission Links

| Item | Location |
| --- | --- |
| Repository | [1017tcs1017tcs/brain-mri-vlm](https://github.com/1017tcs1017tcs/brain-mri-vlm) |
| Experiment dashboard | [W&B · Brain MRI classification, speed and accuracy][dashboard] |
| Final report | `deliverables/Team32_HPML_Final_Report.pdf` (pending upload) |
| Presentation | [Repository copy](deliverables/Team32_HPML_Final_Presentation.pptx) (earlier version) |

## 1. Problem Statement

SmolVLM assigns each brain MRI one label from four choices — glioma, meningioma, pituitary tumor or no tumor. CPU image preparation took most of the time per batch, limiting how many images the system could process per second. We aimed to reduce inference latency or peak GPU memory while limiting the drop in macro-F1 to 0.02.

## 2. Model and Setup

| Component | Configuration |
| --- | --- |
| Model | `HuggingFaceTB/SmolVLM-500M-Instruct`, revision `753c175`, 500 million parameters |
| Adaptation | Three epochs of rank-16 LoRA on the language decoder. We froze the vision encoder and connector, then merged the adapters for FP16 inference. |
| Inference changes | We shortened the longest image edge and scored the first token of each label directly. We tested INT8 and NF4 separately. |
| Hardware | One NVIDIA RTX A6000 per benchmark job and four CPU threads on Columbia's Insomnia cluster |
| Software | Linux, Python 3.11.18, CUDA 12.6, PyTorch 2.9.1, Transformers 4.57.1, PEFT 0.17.1 and bitsandbytes 0.48.2 |

Masoud Nickparvar's [Brain Tumor MRI Dataset, version 2][data] contains 7,200 images under CC BY 4.0. We kept the original 1,600 test images. Duplicate, conflicting-label and patient-group checks excluded 1,742 training images, leaving 3,279 for training and 579 for validation. The split counts are in `configs/split-summary.json`.

## 3. Baseline, Bottleneck and Optimizations

**Baseline.** The merged FP16 model used a 2,048-pixel longest edge and greedy generation. It averaged **1,424.63 ms per batch of four** in the matched comparison.

**Bottleneck.** In a separate [PyTorch Profiler study](experiments/07-stage-profile/summary.json), CPU preprocessing accounted for **74.2%** of batch time. We used synchronized stage timings to locate the bottleneck and uninstrumented runs to measure speedups.

| Hypothesis | Optimization | Predicted effect | Measured effect |
| --- | --- | --- | --- |
| A smaller image requires fewer tiles. | Reduce the longest edge to 1,024 pixels and keep greedy generation. | Less CPU preprocessing and vision encoding time | 478.85 ms per batch, 2.98× faster than baseline |
| Each class has a distinct first token. | Score those tokens directly at 1,024 pixels. | Skip subsequent decoding steps | 413.50 ms per batch, 1.16× faster than resizing alone |
| Lower precision reduces weight storage. | Test INT8 and NF4 at 2,048 pixels with greedy generation. | Lower peak GPU memory | Only NF4 reduced the peak. Both were slower than their FP16 control. |

## 4. Results Summary

**Reducing the longest edge and scoring labels directly increased throughput by 3.45×, with a 0.0141 drop in test macro-F1.**

| Metric | FP16 baseline | FP16 optimized | Change |
| --- | ---: | ---: | ---: |
| Mean batch latency | 1,424.63 ms | 413.50 ms | −71.0% |
| Median batch latency | 1,425.87 ms | 412.80 ms | −71.0% |
| Throughput | 2.81 images/s | 9.67 images/s | 3.45× |
| Peak allocated GPU memory | 2.776 GiB | 1.504 GiB | −45.8% |
| Validation macro-F1 | 0.8563 | 0.8591 | +0.0028 |
| Test macro-F1 | 0.7972 | 0.7831 | −0.0141 |

**Sources.** The [benchmark results](experiments/12-combined/runs/14397905/summary.json) cover rows 1–5 (job `14397905`). The [test results](experiments/13-final-evaluation/runs/14397907/summary.json) cover row 6 (job `14397907`). Changes use unrounded values.

**Measurement method.** We ran all three FP16 settings on the same GPU. For each seed (42, 43 and 44), we rotated the order and replayed the same 10 warm-up and 50 timed validation batches of four images. We synchronized CUDA before reading cached files and after parsing labels. We used the test set only to measure quality.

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

## 6. How to Reproduce

### 6.1 Environment

```bash
git clone https://github.com/1017tcs1017tcs/brain-mri-vlm.git
cd brain-mri-vlm
```

For the saved results, go straight to **6.6**. Sections 6.1–6.5 cover fresh runs on Insomnia. The Slurm jobs use an RTX A6000. `requirements.txt` pins the recorded cluster environment. A clean cluster reinstall is unverified.

<details>
<summary>Set up the cluster environment</summary>

Run these commands from the repository root on a compute node with network access. Restore the exports and reactivate the environment when starting a new shell.

```bash
export MRI_WORK="/insomnia001/depts/edu/users/$USER"
export MRI_CONDA_ENV="$MRI_WORK/envs/smolmri"
export HF_HOME="$MRI_WORK/cache/huggingface"
export KAGGLEHUB_CACHE="$MRI_WORK/cache/kaggle"
export TMPDIR="$MRI_WORK/tmp"
mkdir -p logs "$HF_HOME" "$KAGGLEHUB_CACHE" "$TMPDIR"
module load anaconda/2023.09
source "$(conda info --base)/etc/profile.d/conda.sh"
conda create -y -p "$MRI_CONDA_ENV" python=3.11.18 pip
conda activate "$MRI_CONDA_ENV"
python -m pip install -r requirements.txt
python -m pip check
```

</details>

### 6.2 Data

Fresh runs require the Kaggle images and team access to the W&B [split manifests][manifests] and [merged checkpoint][weights]. The offline quickstart skips those downloads.

<details>
<summary>Restore the frozen split, input images and model files</summary>

Use the W&B CLI in a separate environment to download the artifacts into the repository root.

```bash
python -m pip install wandb==0.31.0
wandb login --host https://api.forge.coreweave.com
wandb artifact get coms6998-team32-fall2026/brain-mri-vlm/brain-mri-manifests:v2 \
  --root data/prepared-v3-conservative-patients
wandb artifact get coms6998-team32-fall2026/brain-mri-vlm/lora-finetune-13927137-checkpoints:v0 \
  --root checkpoints/lora-finetune/13927137
```

Return to the cluster environment and cache the source images and pinned model before submitting jobs.

```bash
python - <<'PY'
from pathlib import Path
import kagglehub
from huggingface_hub import snapshot_download

source = Path(kagglehub.dataset_download(
    "masoudnickparvar/brain-tumor-mri-dataset/versions/2"
)).resolve()
assert (source / "Training").is_dir() and (source / "Testing").is_dir()
Path("logs/source-root.txt").write_text(str(source) + "\n")
snapshot_download(
    "HuggingFaceTB/SmolVLM-500M-Instruct",
    revision="753c1752602b5e739af7a7fa6947a635051897a3",
    allow_patterns=["*.json", "*.txt", "*.safetensors"],
)
PY
```

</details>

### 6.3 Baseline and Optimized Runs

Submit from the checkout root. Experiment 12 runs the baseline and both 1,024-pixel settings together. Use it for the headline comparison. Each job writes to its own `runs/<job-id>/` directory inside the experiment folder.

```bash
sbatch experiments/06-baseline-benchmark/run.sbatch
sbatch experiments/12-combined/run.sbatch
sbatch experiments/10-quantization/run.sbatch
```

<details>
<summary>Optional training and ResNet-18 reference runs</summary>

The default checkpoint is `checkpoints/lora-finetune/13927137/merged-fp16`. To train another adapter, submit `sbatch experiments/05-lora-finetune/run.sbatch`. When it finishes, set `MRI_MERGED_MODEL` to the new `merged-fp16` directory before benchmarking.

We fine-tuned ImageNet-pretrained ResNet-18 for five epochs with AdamW, batch size 32 and a learning rate of `1e-4`. The final epoch had the highest validation macro-F1. Use a fresh run ID and keep the weights outside Git.

```bash
id="resnet-$(date +%Y%m%d-%H%M%S)"
ref="experiments/11-resnet18/runs/$id"
export MRI_RESNET="$PWD/checkpoints/resnet18/$id.pt"
python -m mri_vlm.experiments.resnet18.run --device "${DEVICE:-cpu}" \
  --source "$(cat logs/source-root.txt)" --output "$ref" --weights "$MRI_RESNET"
python -m mri_vlm.experiments.resnet18.verify --run-dir "$ref" --weights "$MRI_RESNET"
```

To repeat the original ResNet-18 inference benchmark, set `MRI_RESNET` to the original selected weights and submit `sbatch experiments/14-resnet18-benchmark/run.sbatch`. Retraining can yield a different checkpoint.

</details>

### 6.4 Evaluation

With the frozen manifests restored, verify the archived validation and test predictions without running new inference.

```bash
python -m mri_vlm.experiments.comparison.verify \
  --run-dir experiments/12-combined/runs/14397905
python -m mri_vlm.experiments.final_evaluation.verify \
  --run-dir experiments/13-final-evaluation/runs/14397907
```

<details>
<summary>Freeze a separate evaluation plan for new runs</summary>

After verifying both comparison jobs, set `QUANT_JOB` and `COMBINED_JOB` to their Slurm IDs. Set `ref` and `MRI_RESNET` to the corresponding ResNet-18 run directory and checkpoint. Use a new plan file for each evaluation. The plan includes the references and the candidates that passed validation.

```bash
export MRI_FREEZE="$PWD/experiments/13-final-evaluation/frozen-${COMBINED_JOB:?}.json"
python -m mri_vlm.experiments.final_evaluation.freeze \
  --quant "experiments/10-quantization/runs/${QUANT_JOB:?}" \
  --combined "experiments/12-combined/runs/${COMBINED_JOB:?}" \
  --resnet-run "${ref:?}" --resnet "${MRI_RESNET:?}" --output "$MRI_FREEZE" &&
  sbatch experiments/13-final-evaluation/run.sbatch
```

</details>

### 6.5 Profiling

```bash
sbatch experiments/07-stage-profile/run.sbatch
```

Decompress `experiments/07-stage-profile/runs/13933296/traces/trace-42.json.gz` and open the JSON in Perfetto to inspect CPU and CUDA events. The original annotation check failed after recording finished. Job `13933535` verified the saved traces using CPU batch markers to avoid counting mirrored GPU ranges twice.

### 6.6 Quickstart: Headline Result

From the repository root, run the following with Python 3.11. This takes under a second on the tested CPU and requires no checkpoints or third-party packages.

```bash
python3 scripts/reproduce.py
```

The script reads the archived timings and predictions selected in `configs/report.json`, checks the saved summaries and writes ten CSV files to `outputs/report/`. Two lines summarize the comparison.

```text
Mean batch time 1424.63 → 413.50 ms (3.45× speedup)
Test macro-F1 0.7972 → 0.7831 (-0.0141), quality gate passed
```

<details>
<summary>Regenerate the figures and example images</summary>

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements/figures.txt
.venv/bin/python scripts/reproduce.py --figures
```

This adds `stage-times.pdf`, `trace.pdf`, `trace.csv` and two example images from the presentation to `outputs/report/`. The stage chart below uses the same measurements as `stage-times.pdf`.

</details>

## 7. Experiment Tracking

In the W&B report linked under **Submission Links**, use `step-07` for profiling, `step-10` for precision, `step-12` for the matched comparison and `step-13` for the held-out test. The last two runs carry both `baseline` and `optimized` tags. The dashboard labels `Original`, `Resized` and `Combined` correspond to `baseline`, `image1024` and `combined` in the saved tables.

## 8. Correctness, Trade-offs and Observations

Before testing, we allowed an absolute macro-F1 drop of at most 0.02 and required zero invalid labels. The optimized model returned valid labels for all 1,600 test images. The estimated drop of 0.0141 met the target, but the report’s 95% confidence interval extended above 0.02.

- **Resizing.** With greedy generation fixed, profiled preprocessing time fell from 1,004.3 to 315.7 ms per batch as the processor handled fewer tiles.
- **Label scoring.** Skipping decoding saved another 65.35 ms per timed batch. The two 1,024-pixel methods agreed on all 579 validation images and all 1,600 test images.
- **Quantization.** Job `14397904` used its own FP16 control. INT8 and NF4 scored 0.8142 and 0.5848 on validation macro-F1. Both missed the 0.8363 floor, so neither advanced to the test set.
- **Image-only reference.** ResNet-18 reached 0.9038 test macro-F1. Its separate A6000 job averaged 21.17 ms per batch of four. The models ran on different nodes, so we report no cross-model speedup.

**Mean CPU preprocessing time per batch (ms)**

```text
2,048 px + generation  ███████████████████████████████▍  1,004.3
1,024 px + generation  █████████▉                          315.7
1,024 px + scoring     █████████▌                          304.4
```

*Experiment 12 used 30 instrumented batches per setting for this profile. Section 4 reports separate timings with profiling disabled.*

## 9. AI Use Disclosure

**Did your team use any AI tool in this project?**

- [ ] No
- [x] Yes, as described below.

OpenAI Codex assisted with planning, coding, debugging, running experiments, checking results and preparing figures. It drafted and revised the report, performance analysis, slides and speaker notes using project documents and archived outputs. Claude helped with label scoring, reproducibility checks and the numerical audit. Antigravity checked the report and slides against prior drafts and course instructions.

| Tool | Work assisted | Files or sections | Checks |
| --- | --- | --- | --- |
| OpenAI Codex | Code, experiments, figures, drafting and revision | `mri_vlm/`, report, slides, notes and README | Recomputed tables from saved logs, regenerated figures and ran the README quickstart |
| Claude | Label scoring and numerical review | `mri_vlm/inference/label_scoring.py` and reported results | Compared label predictions and recomputed metrics |
| Antigravity | Review of project documents | Report and presentation | Compared drafts with the course instructions |

## 10. License and Citation

The team's original code is released under the MIT License in `LICENSE`. The dataset, pretrained models and third-party software retain their own licenses.

```bibtex
@misc{team322026hpml,
  title  = {Profile-Driven Inference Optimization of {SmolVLM} for Brain {MRI} Classification},
  author = {Shi, Owen and Tan, Chengshun and Hsiao, Ai and Giang, Trung Kien},
  year   = {2026},
  note   = {HPML Fall 2026 Final Project, Columbia University},
  url    = {https://github.com/1017tcs1017tcs/brain-mri-vlm}
}
```

For questions, open an issue in this repository.

[dashboard]: https://forge.coreweave.com/wandb/coms6998-team32-fall2026/brain-mri-vlm-results/reports/Brain-MRI-classification-Speed-and-accuracy--VmlldzoxODQ0ODE2Ng
[data]: https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset/versions/2
[manifests]: https://forge.coreweave.com/wandb/coms6998-team32-fall2026/brain-mri-vlm/artifacts/dataset-manifests/brain-mri-manifests/v2
[weights]: https://forge.coreweave.com/wandb/coms6998-team32-fall2026/brain-mri-vlm/artifacts/model/lora-finetune-13927137-checkpoints/v0
