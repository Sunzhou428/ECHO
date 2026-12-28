# ECHO

ECHO chooses how many GPU streaming multiprocessors (SMs) to give an image encoder and a text decoder when they can run together. It makes a new decision at each eligible image launch using predicted latency, the active decode batch, completed requests and live KV-cache occupancy.

The demo runs **GLM-OCR on one NVIDIA GeForce RTX 4090** using vLLM and CUDA Green Contexts. Six synthetic pages and a fitted [default configuration](configs/default.json) are included. Bring a local checkpoint. You can try the demo without collecting calibration data.

## Quick start

Run from the root of the source checkout. Use an idle, dedicated GPU; `--gpu` is the physical index shown by `nvidia-smi`. The launcher starts its own NVIDIA MPS daemon with temporary pipe and log directories and stops it on exit.

**Tested environment**

| Component | Version / requirement |
| --- | --- |
| Host | Linux x86-64, Python 3.12.3 |
| GPU | GeForce RTX 4090, 24 GB, 128 SMs |
| NVIDIA | Driver 580.95.05, CUDA 13.0, `nvidia-smi` and `nvidia-cuda-mps-control` on `PATH` |
| Inference | vLLM 0.22.0, PyTorch 2.11.0+cu130, Transformers 5.9.0 |
| Other packages | cuda-python and cuda-bindings 13.3.1, NumPy 2.3.5, Pillow 12.3.0 |

If your environment already matches, skip installation. Otherwise, with a compatible CUDA driver and Python 3.12, install the pinned dependencies in your chosen environment:

```bash
python -m pip install -e '.[serving]'
python -c 'import torch, vllm; print(torch.__version__, vllm.__version__)'
```

Check that this prints `2.11.0+cu130 0.22.0`. The adapter checks the PyTorch build and relies on vLLM 0.22.0 scheduler internals. Keep Python assertions enabled. The installable package contains the policy; the GPU demo and calibration scripts run from the checkout.

Download the full [GLM-OCR checkpoint](https://huggingface.co/zai-org/GLM-OCR) separately, including the processor, tokenizer and chat template. The launcher checks the exact `config.json` bytes against `signature.model_config_sha256` in the default configuration. Use a trusted checkpoint; this check only identifies the configuration.

```bash
export MODEL=/path/to/GLM-OCR
export GPU=0
nvidia-smi
python examples/demo.py --model "$MODEL" --gpu "$GPU"
```

The demo warms up twice, checks encoder numerics, then submits six pages concurrently. It prints the OCR text and a summary. Example from a single run:

```text
--- page1.png (stop) ---
ECHO / Reading log 01

Record 001 Shelf B Section 01 021 pages
...
ECHO: {"completed": 6, "weight": 12.887788778877887, "predictions": 32, "normal": {"E120D16_overlap8": 4}, "dependent": {}}
```

`predictions` counts valid cost estimates, including scheduler lookups. `normal` and `dependent` count actual encoder calls per split, respectively during ordinary decode and when a request is waiting for its image. Full-GPU work can also occur. Counts depend on timing and input; this example is a functional check, not a throughput benchmark.

### Use your own images

```bash
python examples/demo.py --model "$MODEL" --gpu "$GPU" --image scan.jpg page.png
```

Each image is one OCR request with the prompt `Text Recognition:`. The adapter allows 1–6,110 image connector tokens after preprocessing, a 24,576-token context and up to 8,192 generated tokens. Start with a small batch; images are loaded into host memory. A single page normally runs without concurrent decoding, so the split counters can be empty.

## How selection works

For each eligible split, [the cost model](echo_method/surface.py) predicts encoder time `T_E` and decode period `T_D` in milliseconds. `N` is the image's connector token count, `B` the decode batch size and `S` the sum of decode context lengths. [The policy](echo_method/policy.py) maximizes:

```text
score = N / T_E(N) + w * B / T_D(N, B, S)
```

`w` starts at 1 and becomes the ratio of cumulative encoder tokens to cumulative output tokens over completed requests. The policy considers eight splits with `E + D − 8 = 128`. Below 50% KV occupancy it can favor a faster encoder one step up; above 80% it can favor faster decoding with fewer encoder SMs. Both corrections retain at least 95% of the peak score.

## Calibration and ports

- [Refit the eight profiles](docs/calibration.md) on your own workload, then pass `--config runs/refit.json` to the same demo. Keep private measurements outside the release.
- [Port to a new model or GPU](docs/migration.md) by adapting the vLLM binding, memory budgets and physical layouts before calibration. The included adapter covers only the environment above.

## Code and tests

| Path | Purpose |
| --- | --- |
| `echo_method/` | Pure Python cost prediction, policy, work ratio, KV helpers and offline replay |
| `runtime/` | vLLM integration, CUDA resources, scheduling and online observations |
| `calibration/` | NumPy fit from fixed-profile events |
| `examples/` | Single-GPU launcher and synthetic input pages |

The tests exercise policy decisions, configuration validation and fitting on synthetic data. They run without a GPU or model weights:

```bash
python -m pip install -e '.[test]'
python -m pytest -q
```
