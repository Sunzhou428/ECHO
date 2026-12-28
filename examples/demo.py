"""Single-GPU GLM-OCR example. Run from the source checkout."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def run(args, tmp):
    gpu = str(args.gpu)

    def query(field, group="gpu"):
        return subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                gpu,
                f"--query-{group}={field}",
                "--format=csv,noheader",
            ],
            text=True,
        ).strip()

    reference = json.loads((ROOT / "configs/default.json").read_text())
    signature = reference["signature"]
    if query("name") != signature["GPU_name"] or query("pid", "compute-apps"):
        raise SystemExit("Select an idle RTX 4090 with --gpu")
    if (
        hashlib.sha256((args.model / "config.json").read_bytes()).hexdigest()
        != signature["model_config_sha256"]
    ):
        raise SystemExit("Expected the supported GLM-OCR checkpoint; check config.json")
    if args.fixed and args.fixed not in reference["models"]:
        raise SystemExit("Unknown fixed profile: " + args.fixed)
    paths = args.image or sorted((ROOT / "examples").glob("page*.png"))
    if not paths or not all(path.is_file() for path in paths):
        raise SystemExit("Supply one or more valid image paths")
    uuid = query("uuid")
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("ECHO_", "V17_", "CUDA_MPS_", "PYTORCH_ALLOC_CONF"))
    }
    env.update(
        CUDA_VISIBLE_DEVICES=gpu,
        CUDA_DEVICE_MAX_CONNECTIONS=str(reference["connections"]),
        PYTHONDONTWRITEBYTECODE="1",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        TOKENIZERS_PARALLELISM="false",
        OPENBLAS_NUM_THREADS="6",
        MKL_NUM_THREADS="6",
        OMP_NUM_THREADS="6",
        VLLM_LOGGING_LEVEL="WARNING",
        HF_HUB_OFFLINE="1",
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        PYTHONPATH=os.pathsep.join(map(str, [ROOT / "runtime", ROOT])),
        ECHO_CONFIG=str(args.config.resolve(strict=True)),
        ECHO_OUTPUT=str(tmp / "output"),
        ECHO_ED_MODE="frontier_group_call",
        ECHO_ED_REQUEST_LOOKAHEAD="1",
        ECHO_OVERLAP_PARTITION="d32_e96",
        ENCODER_READY_MODE="d32",
        U_PARALLEL_D_SMS="32",
        V17_DEP_KV10="1",
        V17_RUNNING_CHECKPOINT="1",
        V17_SKIP_OVERRIDDEN_JUDGE2="1",
        V17_PLAN_COMMIT="1",
        V17_BORROW_INDEPENDENT="0",
        RUNTIME_V2_MPS_MAP=json.dumps({gpu: uuid}),
    )
    model = str(args.model.resolve())
    # Inspect the vLLM architecture before MPS changes CUDA visibility to a UUID.
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, config; from vllm.config import ModelConfig; ModelConfig(model=sys.argv[1])",
            model,
        ],
        env=env,
        check=True,
    )
    if query("pid", "compute-apps"):
        raise SystemExit("GPU became busy during model inspection")
    if args.fixed:
        env.update(ECHO_FIXED_PROFILE=args.fixed, ECHO_DSTEP_LOG="1")
    output = tmp / "output"
    output.mkdir()
    for key, folder in [
        ("CUDA_MPS_PIPE_DIRECTORY", "pipes"),
        ("CUDA_MPS_LOG_DIRECTORY", "log"),
    ]:
        (tmp / folder).mkdir()
        env[key] = str(tmp / folder)
    mps = ["nvidia-cuda-mps-control"]
    subprocess.run(mps + ["-d"], env=env, check=True)
    try:
        subprocess.run(
            [sys.executable, str(ROOT / "runtime/serve.py"), model, *map(str, paths)],
            env=env,
            check=True,
        )
    finally:
        subprocess.run(mps, input="quit\n", text=True, env=env, check=True)
    if args.fixed:
        import shutil

        files = [output / "DSTEP.jsonl", output / "E_EVENT_SCALARS.jsonl"]
        for file in files:
            count = 0
            if file.is_file():
                with file.open() as stream:
                    for line in stream:
                        event = json.loads(line)
                        if event["profile"] == args.fixed and (
                            event.get("paired")
                            or event.get("source") == "original_observe_E"
                        ):
                            count += 1
            if not count:
                raise SystemExit(
                    f"No usable {file.name} events for {args.fixed}. Try more concurrent pages."
                )
            print(f"{file.name}: {count} usable events")
        args.save.mkdir(parents=True, exist_ok=False)
        for file in files:
            shutil.copyfile(file, args.save / file.name)
        print("Calibration events:", args.save)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", type=Path, required=True, help="local GLM-OCR directory"
    )
    parser.add_argument("--gpu", type=int, default=0, help="physical nvidia-smi index")
    parser.add_argument("--image", type=Path, nargs="+", help="one or more image files")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/default.json")
    parser.add_argument("--fixed", help="calibration only: pin an overlap-8 profile")
    parser.add_argument(
        "--save", type=Path, help="new directory for fixed-profile events"
    )
    args = parser.parse_args()
    if bool(args.fixed) != bool(args.save) or (args.save and args.save.exists()):
        parser.error("Use --fixed and --save together with a new directory")
    if args.gpu < 0 or not __debug__:
        parser.error("Use a nonnegative GPU index and enable Python assertions")
    with (
        open(f"/tmp/echo-gpu-{args.gpu}.lock", "a") as lock,
        tempfile.TemporaryDirectory(prefix="echo-", dir="/tmp") as tmp,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args, Path(tmp))


if __name__ == "__main__":
    main()
