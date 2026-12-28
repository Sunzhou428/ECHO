# Refitting the joint cost model

Use the [quick start](../README.md#quick-start) first. Calibration here replaces the eight joint encoder/decode fits for the same GLM-OCR and RTX 4090 adapter. `configs/default.json` contains fitted coefficients, validity domains, resource budgets and the runtime signature. Keep it unchanged as the reference for both fitting and loading.

## 1. Check event collection

With `MODEL` and `GPU` set as in the quick start, run one fixed profile on the bundled pages:

```bash
python examples/demo.py --model "$MODEL" --gpu "$GPU" \
  --fixed E104D32_overlap8 --save runs/smoke
```

Use a **new** output directory for each run. `--fixed` pins eligible joint launches; native full-GPU work still runs as needed. The launcher reports usable event counts. If there is no overlap, try more concurrent pages with longer OCR outputs. The bundled pages exercise the pipeline and have a single image geometry. They are insufficient for fitting a useful surface.

## 2. Collect representative batches

Use multiple batches of local pages covering different sizes, text densities and batch sizes. For example, put a different batch of PNGs in each subdirectory of `pages/` and run this Bash loop. Use a fresh `runs/sweep` for a new campaign.

```bash
set -e
for batch in pages/*/; do
  for e in 64 72 80 88 96 104 112 120; do
    profile="E${e}D$((136-e))_overlap8"
    python examples/demo.py --model "$MODEL" --gpu "$GPU" \
      --image "$batch"*.png --fixed "$profile" \
      --save "runs/sweep/$(basename "$batch")/$profile"
  done
done
```

The launcher uses the serving configuration, including `CUDA_DEVICE_MAX_CONNECTIONS=32`. Each invocation starts a fresh engine and keeps two files locally:

- `E_EVENT_SCALARS.jsonl`: fit `visual_GPU_event_ms` against `E_connector_tokens` for `source=original_observe_E` on a supported profile.
- `DSTEP.jsonl`: fit the complete `period_ms` for paired pure decode steps against `B`, `S` and `N` on a supported profile. A GPU-only event time would omit host costs.

Keep each pair together. Each containing directory defines one run. The fitter requires **at least 60 usable encoder events and 300 paired decode steps per profile**. These counts alone cannot guarantee a good fit. Cover the workload range you intend to serve; repeated identical pages leave the model underdetermined.

## 3. Fit and use the result

```bash
python calibration/fit.py runs/sweep --out runs/refit.json
python examples/demo.py --model "$MODEL" --gpu "$GPU" --config runs/refit.json
```

The fitter searches recursively and accepts multiple non-overlapping roots. It prints per-profile counts, rejects duplicate directories and insufficient samples, and creates a new file only after fitting all profiles. It copies the runtime signature, auxiliary priors, domains and memory budgets from the default. The supported domain remains `N=1..6110`, `B=1..128`, `S=0..271808`.

For each profile, with `n=N/1000`, the model in milliseconds is:

```text
T_E = c0 + c1*n + c2*n²
T_D = max(a0 + aB*B + aN*n, b0 + bS*S/131072)
```

Encoder coefficients use least squares. The decoder solver alternates branch assignment and constrained regression (`aB, bS >= 0`). The measured period includes gaps, so `gap_coefficients` stays zero.

Inspect the printed leave-one-run-out relative errors (%). The two numbers are the test-count-weighted averages of fold means and fold 90th percentiles. A fold needs at least 30 held-out and 100 training encoder events, or 200 held-out and 500 training decoder steps. `None` means no eligible fold. Test the resulting file on separate pages and check actual split counts before using it for experiments.

Startup also measures local Green Context encoder and handoff costs during warm-up. These auxiliary estimates start from the current run; the release distributes no historical startup samples. The concurrent demo does not reproduce a timed arrival trace.
