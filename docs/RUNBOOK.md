# RUNBOOK

Two ways to run the experiments:

| route | used for | section |
|---|---|---|
| **Google Colab** (any GPU runtime) | T3 leakage: the final runs of 2026-11-24 | [Running T3 on Colab](#running-t3-on-colab) |
| **Leonardo/CINECA** (Slurm, A100) | T1 and T2, and the superseded July T3 runs | [Running on Leonardo](#running-on-leonardo) |

Our Leonardo allocation has ended, so the Leonardo instructions document how the T1/T2 results were
produced; any new run should use the Colab route or a local GPU.

## Running T3 on Colab

The notebook `notebooks/t3_colab.ipynb` clones this repository from GitHub, downloads each model,
runs `t3_leakage/run_leakage.py` and hands back a zip of the result files. Nothing runs on your own
machine.

### Before the first run
1. **Push your changes.** The notebook clones the `main` branch from GitHub, so unpushed edits are not
   used.
2. **Hugging Face token.** In Colab, open the key icon (Secrets) in the left sidebar and add a secret
   named `HF_TOKEN`. Mistral-7B-Instruct-v0.3 and Llama-3.1-8B-Instruct are gated: accept their
   licences on huggingface.co with the same account first. TinyLlama and the two Qwen models need no
   token.
3. **GitHub token** (only if the repository is private): add a second secret named `GH_TOKEN`.

### Run
1. Open https://colab.research.google.com/github/hassanmahmad/turboquant-exp/blob/main/notebooks/t3_colab.ipynb
2. Runtime > Change runtime type > a GPU. A 24 GB or larger GPU (L4, A100) holds the 7-8B models
   fully; on a smaller GPU part of the model is placed on the CPU, which is slower.
3. In the models cell, choose the models (comment out any you do not want) and the preset:

   | `PRESET` | configs | output folder |
   |---|---|---|
   | `pi-robust` (default) | FP baseline and `turbo_k3v4`, with the public, naive secret-Π and Π-robust (8 rotations) attackers | `results/t3_leakage/<model>-pi-robust/` |
   | `ci-rerun` | the full grid: `fp16`, `turbo_k8v4`, `turbo_k3v4`, `turbo_k3v4_nc`, `int3`, `kivi3`, `fp8` | `results/t3_leakage/<model>-ci-rerun/` |

4. Runtime > Run all. The last cell downloads `t3_results.zip` to your computer.

A model whose `leakage.json` already exists in the session is skipped, so after a disconnect you can
run all cells again and only the missing models are redone. Each model is deleted after its run to
free disk space.

**Time.** The runner's own timer recorded 1-6 minutes per model on the 2026-11-24 runs (TinyLlama
fastest, Qwen3-8B slowest). The model download comes on top of that.

### After the run
1. Unzip `t3_results.zip` into `results/t3_leakage/`. Each model becomes one folder holding
   `leakage.json`.
2. Delete the zip so it is not committed, then commit the new result folders.
3. The summary cell of the notebook prints the per-layer verdicts; `reports/T3_leakage.md` explains
   how to read them.

### Settings
The notebook passes the preset as environment variables to the runner. To change anything else, add
it to the preset's dictionary in the models cell, for example `"T3_LAYERS": "0,-1"` or
`"T3_SPLITS": "10"`. All variables are listed in `t3_leakage/README.md`. The runner forces
offline loading (`HF_HUB_OFFLINE=1`), which is why the notebook downloads each model to a local folder
first.

### Running T3 without Colab
On any machine with a GPU and the Python environment installed:
```bash
python scripts/download_model.py --preset tinyllama_1_1b
MODEL_ID=<local model dir> MODEL_TAG=<tag> OUTPUT_DIR=results/t3_leakage/<tag> \
  python t3_leakage/run_leakage.py
```
The defaults match the `ci-rerun` preset plus the Π-robust attacker for `turbo_k3v4`. Set
`T3_ROBUST_ROTATIONS=0` to skip it.

## Running on Leonardo

End-to-end: set up the env, fetch models offline, validate the stack, run the sanity benchmark.
Compute nodes have **no internet**, so anything that downloads runs on a **login** node.

### 0. One-time setup (login node)
```bash
ssh <user>@login.leonardo.cineca.it
git clone <repo-url> ~/turboquant-exp && cd ~/turboquant-exp
./env/setup_leonardo_env.sh                  # venv at $SCRATCH/venvs/tqsec (+ scipy, datasets, pytest)
source $SCRATCH/venvs/tqsec/bin/activate
cp env/.env.example .env && nano .env        # set HF_TOKEN for gated models
source env/load_env.sh
```

### 1. Download models to $SCRATCH (login node, online)
`download_model.py` uses `snapshot_download(local_dir=...)` → real files in a flat dir (this
also avoids the transformers 4.57.3 `additional_chat_templates` 404: local dirs load
offline, never a repo id online).
```bash
python scripts/download_model.py --preset tinyllama_1_1b          # smoke model
python scripts/download_model.py --preset qwen2.5_7b_instruct     # scos-lab's tested ceiling
python scripts/check_hf_access.py meta-llama/Llama-3.1-8B-Instruct   # gated: check first
python scripts/download_model.py --preset llama3.1_8b_instruct
```

### 2. Validate the stack on a GPU node
```bash
sbatch slurm/check_environment.slurm
# logs/env-*.out: library versions, CUDA, turboquant round-trip, tqsec import
python scripts/diff_twin_smoke.py
```

### 3. Run the sanity benchmark (NIAH across FP-KV + all quantizers)
```bash
./scripts/submit_sanity.sh tinyllama-1.1b-chat-v1.0 $SCRATCH/models/tinyllama-1.1b-chat-v1.0   # smoke first
./scripts/submit_sanity.sh qwen2.5-7b-instruct      $SCRATCH/models/qwen2.5-7b-instruct
# results -> results/sanity/<model_tag>/sanity_benchmark.json  (found-rate per config)
```
Expected shape: FP-KV highest; `turbo_k8v4`/`turbo_k3v4` ~quality-neutral; `turbo_3bit` starts to
drop, matching the paper. This is also where TurboQuant should beat INT (real KV has the
outlier channels synthetic data lacks).

### Knobs (env vars; override per submit or in the .slurm)
```
NIAH_LENGTHS=1024,2048,4096   NIAH_DEPTHS=0.1,0.5,0.9   MAX_NEW_TOKENS=24
QUANT_CONFIGS=fp16,turbo_k3v4,int3     # run a subset for quick iteration
```
The vendored research layer is **pure NumPy** → long contexts are slow. Start short, scale up.

### Monitor
```bash
squeue -u $USER
sacct -j <jobid> --format=JobID,JobName,State,Elapsed,ExitCode
```

### Cluster specifics (in the .slurm headers)
account `IscrC_VisLLMs` · partition `boost_usr_prod` · `gpu:1` · modules `python/3.11.7` +
`cuda/12.2` · venv `$SCRATCH/venvs/tqsec`. Override `PROJECT_ROOT`/`VENV_DIR`/`MODEL_ID` via
`--export` (see `scripts/submit_sanity.sh`).

### Gotchas (see docs/VALIDATION.md)
- The vendored `kv_cache.py` is CPU-only; `tqsec` restores device/dtype, so GPU runs work.
- Always run jobs with `HF_HUB_OFFLINE=1` (the .slurm files set it); compute nodes are offline.
