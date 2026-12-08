"""Stage C SFT on Modal: Halo's `sft` on 4x B200 at EP4, from the image's own Halo 1.3.0, with rows from sft_rows.py.
A run lives on the `halo-runs` Volume under /runs/<run>: its rows, the DatasetDict made from them, the config as run,
the log and the merged bf16 checkpoint. `check` validates a run's config with Halo's parser on CPU; `train` trains;
`push` uploads the merged checkpoint to a private HF repo from a CPU container. From this folder:
  modal run modal_sft.py::check --run <name> --rows <rows.jsonl> [--overrides key=value,...]
  modal run modal_sft.py::train --run <name> --rows <rows.jsonl> [--overrides key=value,...] [--test-rows N]
  modal run modal_sft.py::push  --run <name> --repo <user>/<repo>"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE.parent.parent / "jinja-templates" / "gpt-oss" / "gpt-oss-harmony.jinja"
CONFIG = HERE / "configs" / "stage-c-sft.yaml"
IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
GPUS = 4
MNT = Path("/mnt/halo")
OPT = Path("/opt/policy_verdict")
WORKSPACE = Path("/workspace")  # the image's own Halo 1.3.0
LOSS = re.compile(r"'loss': '?([0-9.eE+-]+|nan|inf)'?")

app = modal.App("policy-verdict-stage-c")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
hf_secret = modal.Secret.from_name("huggingface-secret")

halo_image = (
    modal.Image.from_registry(IMAGE)
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12'")
    .env(
        {
            "PYTHONPATH": str(WORKSPACE),
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": f"{MNT}/hf",
            "HF_DATASETS_CACHE": f"{MNT}/hf/datasets",
            "TMPDIR": f"{MNT}/tmp",
            "HALO_DATA_ROOT": str(MNT),
        }
    )
    .add_local_file(CONFIG, str(OPT / "stage-c-sft.yaml"))
    .add_local_file(TEMPLATE, str(OPT / "gpt-oss-harmony.jinja"))
)
hub_image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub>=1.0,<2")


def run_dir(run: str) -> Path:
    if not re.fullmatch(r"[a-z0-9][a-z0-9._-]*", run):
        raise ValueError(f"run name {run!r}: use lowercase letters, digits, '.', '_' and '-'")
    return MNT / "runs" / run


def read_scalar(text: str) -> int | float | bool | str:
    """An override value: an int, a float, true or false, else the string itself (YAML 1.1 would read `no` as false,
    which `eval_strategy=no` must not become)."""
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    return {"true": True, "false": False}.get(text.lower(), text)


def parse_overrides(text: str) -> dict:
    """`key=value,...` as a dict of scalars."""
    out = {}
    for pair in filter(None, (p.strip() for p in text.split(","))):
        key, _, value = pair.partition("=")
        if not value:
            raise ValueError(f"override {pair!r} is not key=value")
        out[key.strip()] = read_scalar(value.strip())
    return out


def run_config(run: str, overrides: dict) -> dict:
    """The run's config: the Stage C YAML with this run's dataset, output dir and overrides."""
    import yaml  # noqa: PLC0415 - in the Halo image only

    config = yaml.safe_load((OPT / "stage-c-sft.yaml").read_text())
    config["dataset"] = str(run_dir(run) / "dataset")
    config["output_dir"] = str(run_dir(run) / "checkpoints")
    unknown = set(overrides) & {"dataset", "output_dir"}
    if unknown:
        raise ValueError(f"{sorted(unknown)} are set per run by the launcher")
    config.update(overrides)
    return config


def validate_config(path: Path) -> list[str]:
    """Parse the config exactly as scripts/training/sft.py does (its dataclasses, unknown keys refused), with a
    bf16-capable device reported as on a training host. Returns notes on what the parse resolved."""
    import importlib.util  # noqa: PLC0415 - the Halo image's modules exist only inside it

    import transformers.training_args as training_args  # noqa: PLC0415

    from halo.configs.parser import HaloArgumentParser  # noqa: PLC0415

    training_args.is_torch_bf16_gpu_available = lambda: True
    spec = importlib.util.spec_from_file_location("halo_sft_entry", WORKSPACE / "scripts" / "training" / "sft.py")
    sft = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = sft
    spec.loader.exec_module(sft)
    parser = HaloArgumentParser((sft.SFTScriptArguments, sft.SFTConfig, sft.ModelArguments, sft.ParallelismArguments))
    script, sft_config, model, parallel = parser.parse_yaml_file(str(path))
    return [
        f"model {model.model_name_or_path}, peft {model.use_peft} r{model.lora_r}/a{model.lora_alpha} "
        f"targets {model.lora_target_modules}",
        f"template {script.chat_template}, force {script.force_chat_template}, marker "
        f"{script.assistant_message_template!r}, effort field {script.reasoning_effort_field}",
        f"reset_sinks {script.reset_sinks}, attn {model.attn_implementation}, balancing {script.moe_balancing}",
        f"ep {parallel.expert_parallel_size} scope {parallel.ep_scope}, merge_expert_lora_on_save "
        f"{parallel.merge_expert_lora_on_save}",
        f"lr {sft_config.learning_rate} {sft_config.lr_scheduler_type} warmup {sft_config.warmup_steps}, "
        f"batch {sft_config.per_device_train_batch_size}x{sft_config.gradient_accumulation_steps}x{GPUS}, "
        f"epochs {sft_config.num_train_epochs}, max_steps {sft_config.max_steps}, max_length {sft_config.max_length}, "
        f"packing {sft_config.packing}, seed {sft_config.seed}, report_to {sft_config.report_to}",
    ]


def render_check(rows: list[dict]) -> list[str]:
    """Render rows with the checkpoint's tokenizer and the image's harmony template, as the trainer does, and check
    the effort line, the analysis channel and the marker the loss mask starts from."""
    from transformers import AutoTokenizer  # noqa: PLC0415 - in the Halo image only

    template = (WORKSPACE / "jinja-templates" / "gpt-oss" / "gpt-oss-harmony.jinja").read_text()
    tokenizer = AutoTokenizer.from_pretrained("openai/gpt-oss-safeguard-20b")
    notes = []
    for row in rows:
        text = tokenizer.apply_chat_template(
            row["messages"], chat_template=template, tokenize=False, reasoning_effort=row["reasoning_effort"]
        )
        assistant = row["messages"][-1]
        expected = (
            "<|start|>assistant<|channel|>analysis<|message|>" + assistant["thinking"] + "<|end|>"
            "<|start|>assistant<|channel|>final<|message|>" + assistant["content"] + "<|return|>"
        )
        if f"Reasoning: {row['reasoning_effort']}" not in text or not text.endswith(expected):
            raise RuntimeError(f"row {row['id']} does not render as a trained harmony turn:\n{text[-600:]}")
        if row["messages"][0]["role"] == "system" and "<|start|>developer<|message|>" not in text:
            raise RuntimeError(f"row {row['id']}: the policy is not rendered as the developer message")
        notes.append(f"{row['id']}: {len(tokenizer(text)['input_ids'])} tokens, renders as expected")
    return notes


def write_dataset(run: str, test_rows: int) -> str:
    """The run's rows as a DatasetDict: `test_rows` held out with seed 42, or, at 0, a two-row test split copied from
    train (for runs that never evaluate)."""
    from datasets import DatasetDict, load_dataset  # noqa: PLC0415 - in the Halo image only

    rows = load_dataset("json", data_files=str(run_dir(run) / "rows.jsonl"), split="train")
    if test_rows:
        split = rows.train_test_split(test_size=test_rows, seed=42)
        data = DatasetDict({"train": split["train"], "test": split["test"]})
    else:
        data = DatasetDict({"train": rows, "test": rows.select(range(min(2, len(rows))))})
    data.save_to_disk(str(run_dir(run) / "dataset"))
    return f"dataset: {len(data['train'])} train rows, {len(data['test'])} test rows, columns {data['train'].column_names}"


def prepare(run: str, overrides_text: str) -> tuple[Path, list[str]]:
    """Write the run's config, validate it, render a few of its rows; the notes say what was checked."""
    import yaml  # noqa: PLC0415 - in the Halo image only

    for sub in ("hf/datasets", "tmp"):
        (MNT / sub).mkdir(parents=True, exist_ok=True)
    path = run_dir(run) / "config.yaml"
    path.write_text(yaml.safe_dump(run_config(run, parse_overrides(overrides_text)), sort_keys=False))
    image_template = (WORKSPACE / "jinja-templates" / "gpt-oss" / "gpt-oss-harmony.jinja").read_bytes()
    local_template = (OPT / "gpt-oss-harmony.jinja").read_bytes()
    if image_template != local_template:
        raise RuntimeError(
            "the image's harmony template differs from the checkout's: the served render would not match"
        )
    notes = ["the image's harmony template matches the checkout's", *validate_config(path)]
    rows = [json.loads(line) for line in (run_dir(run) / "rows.jsonl").read_text().splitlines() if line]
    by_kind = {}
    for row in rows:
        by_kind.setdefault((row["reasoning_effort"], row["source"]), row)
    notes += render_check(list(by_kind.values()))
    return path, notes


@app.function(image=halo_image, volumes={str(MNT): volume}, secrets=[hf_secret], cpu=4, memory=16384, timeout=1800)
def check_remote(run: str, overrides: str) -> list[str]:
    volume.reload()
    _, notes = prepare(run, overrides)
    volume.commit()
    return notes


@app.function(
    image=halo_image,
    gpu=f"B200:{GPUS}",
    volumes={str(MNT): volume},
    secrets=[hf_secret],
    timeout=6 * 3600,
)
def train_remote(run: str, overrides: str, test_rows: int) -> dict:
    volume.reload()
    path, notes = prepare(run, overrides)
    notes.append(write_dataset(run, test_rows))
    log_path = run_dir(run) / "train.log"
    command = ["torchrun", f"--nproc_per_node={GPUS}", "scripts/training/sft.py", str(path)]
    with log_path.open("w") as log:
        process = subprocess.Popen(command, cwd=WORKSPACE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in process.stdout:
            sys.stdout.write(line)
            log.write(line)
        returncode = process.wait()
    volume.commit()
    log = log_path.read_text()
    checkpoints = sorted((run_dir(run) / "checkpoints").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    return {
        "returncode": returncode,
        "notes": notes,
        "losses": [float(x) for x in LOSS.findall(log)],
        "checkpoint": str(checkpoints[-1]) if checkpoints else None,
        "checkpoint_files": sorted(p.name for p in checkpoints[-1].iterdir()) if checkpoints else [],
    }


@app.function(image=hub_image, volumes={str(MNT): volume}, secrets=[hf_secret], cpu=8, memory=16384, timeout=4 * 3600)
def push_remote(run: str, repo: str) -> str:
    from huggingface_hub import HfApi  # noqa: PLC0415 - in the hub image only

    checkpoints = sorted((run_dir(run) / "checkpoints").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    if not checkpoints:
        raise RuntimeError(f"run {run} has no checkpoint")
    api = HfApi()
    api.create_repo(repo, private=True, exist_ok=True)
    api.upload_large_folder(
        repo_id=repo,
        folder_path=str(checkpoints[-1]),
        repo_type="model",
        ignore_patterns=["resume_adapter*", "resume_adapter/**", "optimizer*", "scheduler*", "rng_state*", "log/**"],
    )
    return f"{checkpoints[-1]} -> https://huggingface.co/{repo}"


def upload_rows(run: str, rows: str) -> None:
    source = Path(rows).resolve()
    if not source.is_file():
        raise SystemExit(f"{source} is not a file")
    with volume.batch_upload(force=True) as batch:
        batch.put_file(str(source), f"/runs/{run}/rows.jsonl")


@app.local_entrypoint()
def check(run: str, rows: str, overrides: str = "") -> None:
    upload_rows(run, rows)
    for note in check_remote.remote(run, overrides):
        sys.stdout.write(note + "\n")


@app.local_entrypoint()
def train(run: str, rows: str, overrides: str = "", test_rows: int = 0) -> None:
    upload_rows(run, rows)
    result = train_remote.remote(run, overrides, test_rows)
    out = HERE / "runs" / "stage-c" / run
    out.mkdir(parents=True, exist_ok=True)
    (out / "train-summary.json").write_text(json.dumps(result, indent=2))
    for note in result["notes"]:
        sys.stdout.write(note + "\n")
    sys.stdout.write(f"losses: {result['losses']}\n")
    sys.stdout.write(f"checkpoint: {result['checkpoint']} ({len(result['checkpoint_files'])} files)\n")
    if result["returncode"] != 0:
        raise SystemExit(result["returncode"])


@app.local_entrypoint()
def push(run: str, repo: str) -> None:
    sys.stdout.write(push_remote.remote(run, repo) + "\n")
