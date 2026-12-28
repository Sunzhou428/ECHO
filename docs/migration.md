# Porting ECHO

Changing `--model` moves the checkpoint location. Changing `--gpu` selects another physical device. Changing the model architecture or GPU type requires a runtime port. The included launcher and `runtime/config.py` validate the GLM-OCR / RTX 4090 configuration; the fitter only replaces the joint cost surface for that configuration.

## Model adapter

1. Run the checkpoint with the target version of vLLM first. Verify native OCR, eager execution, the attention backend, and the synchronous V1 scheduler with one worker. Review `runtime/scheduler/v20_native_plan.py` for assumptions such as a single full-attention KV group. `v17_native_plan.py` builds part of its scheduling logic from the installed vLLM source; revalidate it when changing versions.
2. Adapt `runtime/serve.py` to the processor, chat template and image placeholders. Measure `N` in embeddings consumed by the decoder. Check it against `request.get_num_encoder_embeds()` and the actual cache tensor. Patch counts before merging can have a different scale.
3. In `runtime/engine/model_binding.py`, bind the native vision tower, check its forward signature and verify the full connector width, shape and dtype. Review `runtime/engine/encoder_graph.py` for the eager call interface. A different output structure needs matching storage, handoff and numerical checks.
4. Profile memory using the target model. Update `runtime/worker.py`, `runtime/config.py` and `runtime/capacity.py` together: measure the workspace and helper buffer, bytes per KV block, native headroom, encoder compute limit and cache slots. Confirm that reserved bytes, free blocks and the scheduler's actual allocation agree. Update model-specific checks in `runtime/engine/head_owned_handoff.py`, the worker and the launcher.

## GPU adapter

1. Check MPS and CUDA Green Context support, the device SM count `M`, and the group sizes actually returned by the driver. Verify physical stream bindings and active SM counts with the CUDA driver API. The current code assumes sixteen groups of eight SMs.
2. Build the physical bank in `runtime/banks.py` and the base, no-decode and fallback resources in `runtime/engine/resources.py` and `partition.py`. For each pair require `E + D − overlap = M` and verify group intersections. Include the helper and full-device paths, even if they never appear in the scored candidate list.
3. Choose a legal set to measure, then use that same set for sampling, fitting and scoring. Update `runtime/selection.py`, `normal.py`, `dependent.py`, `resource_variant.py` and the adapter's fallback profiles. Review the minimum encoder width (64) and one-step correction (8) in `echo_method/policy.py`. Record any changes to the rule or connection count as a separate configuration.

## Calibration and validation order

- Establish a separate reference configuration for the port. Update `runtime/startup_signature.py`, the launcher's checks and the configuration loader to match the actual model, GPU, backend, precision and layout. Keep the original reference reproducible.
- Measure auxiliary costs before relying on dynamic scheduling: native decode versus context and batch, solo encoder versus connector length, and joint/fallback timings for the scheduler's supported shapes. Fit the corresponding `runtime.registry`, `native_D`, `solo` and `fallback` features and domains consumed by `runtime/capacity.py` and `runtime/selection.py`. The public joint fitter does not generate these priors or bootstrap a new hardware adapter. A new port needs its own fixed-layout measurement path before valid cost predictions exist.
- Compare native and Green Context outputs on the same inputs. Exercise full-device, ordinary and dependency paths. Confirm the requested split matches the actual streams, and ensure no pending requests, pins or encoder reservations remain after the run.
- Adapt the template and profile list for [fixed-profile calibration](calibration.md). Collect independent runs, fit all profiles and check held-out errors. Feed the fitted file into serving. Verify decisions against `echo_method.policy.choose` for the same `(N, B, S, w, u)` snapshots, including both KV thresholds and out-of-domain inputs.

Only GLM-OCR on the RTX 4090 has been exercised with this demo. The steps above describe engineering work for a port; automatic device discovery and calibration for arbitrary hardware are outside this adapter.
