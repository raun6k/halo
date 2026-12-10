"""Training on Modal, 4x B200 at EP4: Stage C SFT (Halo's `sft`, rows from sft_rows.py) and Stage D SMPO (Halo's
`smpo`, pairs from smpo_pairs.py), picked by `--method sft|smpo`. It runs this checkout's Halo
(`halo/`, `scripts/`, `jinja-templates/` mounted over the image's /workspace, where its editable install points) on
the 1.3.0 image, not the image's own copy: 1.3.0
masks the analysis channel of a harmony row under the `<|start|>assistant` marker, which the checkout trains.
A run lives on the `halo-runs` Volume under /runs/<run>: its rows, the DatasetDict made from them, the config as run,
the log and the merged bf16 checkpoint. `check` validates a run's config with the method's own Halo parser and renders
its rows on CPU; `train` trains; `push` uploads the merged checkpoint to a private HF repo from a CPU container. From
this folder:
  modal run modal_sft.py::check --run <name> --rows <rows.jsonl> [--method smpo] [--overrides key=value,...]
  modal run modal_sft.py::train --run <name> --rows <rows.jsonl> [--method smpo] [--overrides ...] [--test-rows N]
  modal run modal_sft.py::push  --run <name> --repo <user>/<repo> [--step N (default the last checkpoint)]"""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
# Per method: its config, its Halo entry script, and the local folder a run's summary lands in.
METHODS = {
    "sft": {"config": "stage-c-sft.yaml", "script": "scripts/training/sft.py", "stage": "stage-c"},
    "sft_v2": {"config": "stage-c-v2-sft.yaml", "script": "scripts/training/sft.py", "stage": "stage-c"},
    "smpo": {"config": "stage-d-smpo.yaml", "script": "scripts/training/preference/smpo.py", "stage": "stage-d"},
    "offline_grpo": {
        "config": "stage-d-offline-grpo.yaml",
        "script": "scripts/training/grpo/offline.py",
        "stage": "stage-d",
    },
}
IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
GPUS = 4
MNT = Path("/mnt/halo")
OPT = Path("/opt/policy_verdict")
HALO = Path("/workspace")
TEMPLATE = HALO / "jinja-templates" / "gpt-oss" / "gpt-oss-harmony.jinja"
MARKER = "<|start|>assistant"
LOSS = re.compile(r"'(?:eval_)?loss': '?([0-9.eE+-]+|nan|inf)'?")
LOGGED = re.compile(r"\{'(?:eval_)?loss': .*?\}")  # matches both training and eval logged metric dicts
PREFERENCE_COLUMNS = ("prompt", "chosen", "rejected", "reasoning_effort")
OFFLINE_GRPO_COLUMNS = ("prompt", "completions", "rewards", "reasoning_effort")

app = modal.App("policy-verdict-training")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
hf_secret = modal.Secret.from_name("huggingface-secret")

halo_image = (
    modal.Image.from_registry(IMAGE)
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12'")
    .env(
        {
            "PYTHONPATH": str(HALO),
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": f"{MNT}/hf",
            "HF_DATASETS_CACHE": f"{MNT}/hf/datasets",
            "TMPDIR": f"{MNT}/tmp",
            "HALO_DATA_ROOT": str(MNT),
        }
    )
    .add_local_dir(HERE / "configs", str(OPT))
    .add_local_file(HERE / "quantize_mxfp4.py", str(OPT / "quantize_mxfp4.py"))
    .add_local_dir(ROOT / "halo", str(HALO / "halo"), ignore=["**/__pycache__"])
    .add_local_dir(ROOT / "scripts", str(HALO / "scripts"), ignore=["**/__pycache__"])
    .add_local_dir(ROOT / "jinja-templates", str(HALO / "jinja-templates"))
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


def run_config(run: str, overrides: dict, method: str) -> dict:
    """The run's config: the method's YAML with this run's dataset, output dir and overrides."""
    import yaml  # noqa: PLC0415 - in the Halo image only

    config = yaml.safe_load((OPT / METHODS[method]["config"]).read_text())
    config["dataset"] = str(run_dir(run) / "dataset")
    config["output_dir"] = str(run_dir(run) / "checkpoints")
    unknown = set(overrides) & {"dataset", "output_dir"}
    if unknown:
        raise ValueError(f"{sorted(unknown)} are set per run by the launcher")
    config.update(overrides)
    return config


def load_entry_script(method: str):
    """The method's Halo entry script as a module, for its argument classes."""
    import importlib.util  # noqa: PLC0415 - the Halo image's modules exist only inside it

    spec = importlib.util.spec_from_file_location(f"halo_{method}_entry", HALO / METHODS[method]["script"])
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def validate_config(path: Path, method: str) -> list[str]:
    """Parse the config exactly as the method's script does (its dataclasses, unknown keys refused), with a
    bf16-capable device reported as on a training host. Returns notes on what the parse resolved."""
    import transformers.training_args as training_args  # noqa: PLC0415 - in the Halo image only

    from halo.configs.parser import HaloArgumentParser  # noqa: PLC0415

    training_args.is_torch_bf16_gpu_available = lambda: True
    entry = load_entry_script(method)
    if method == "offline_grpo":
        parser = HaloArgumentParser(
            (entry.OfflineGRPOScriptArguments, entry.OfflineGRPOConfig, entry.ModelArguments, entry.ParallelismArguments)
        )
        script, grpo, model, parallel = parser.parse_yaml_file(str(path))
        return [
            f"model {model.model_name_or_path}, peft {model.use_peft} r{model.lora_r}/a{model.lora_alpha} "
            f"targets {model.lora_target_modules}",
            f"template {script.chat_template}, force {script.force_chat_template}, "
            f"effort field {script.reasoning_effort_field}, generate_eval_examples {script.generate_eval_examples}",
            f"reset_sinks {script.reset_sinks}, attn {model.attn_implementation}, balancing {script.moe_balancing}",
            f"ep {parallel.expert_parallel_size} scope {parallel.ep_scope}, merge_expert_lora_on_save "
            f"{parallel.merge_expert_lora_on_save}",
            f"offline_grpo loss={grpo.loss_type} adv={grpo.advantage_method} pg={grpo.policy_gradient_formulation} "
            f"kl_beta={grpo.kl_beta} min_log_prob={grpo.initial_min_log_prob}->{grpo.min_log_prob} "
            f"drop_degen={grpo.drop_degenerate_groups} chunked={grpo.use_chunked_grpo_logprobs}",
            f"lr {grpo.learning_rate} {grpo.lr_scheduler_type} warmup {grpo.warmup_steps}, "
            f"batch {grpo.per_device_train_batch_size}x{grpo.gradient_accumulation_steps}x{GPUS}, "
            f"epochs {grpo.num_train_epochs}, max_steps {grpo.max_steps}, "
            f"max_prompt_length {grpo.max_prompt_length}, max_completion_length {grpo.max_completion_length}, "
            f"seed {grpo.seed}, report_to {grpo.report_to}",
        ]
    if method == "smpo":
        parser = HaloArgumentParser(
            (entry.SMPOScriptArguments, entry.SMPOConfig, entry.ModelArguments, entry.ParallelismArguments)
        )
        script, smpo, model, parallel = parser.parse_yaml_file(str(path))
        return [
            f"model {model.model_name_or_path}, peft {model.use_peft} r{model.lora_r}/a{model.lora_alpha} "
            f"targets {model.lora_target_modules}",
            f"template {script.chat_template}, force {script.force_chat_template}, "
            f"effort field {script.reasoning_effort_field}",
            f"reset_sinks {script.reset_sinks}, attn {model.attn_implementation}, balancing {script.moe_balancing}",
            f"ep {parallel.expert_parallel_size} scope {parallel.ep_scope}, merge_expert_lora_on_save "
            f"{parallel.merge_expert_lora_on_save}",
            f"smpo beta {smpo.beta} margin {smpo.initial_margin}->{smpo.target_margin} loss {smpo.loss_type} "
            f"chosen_sft_ratio {smpo.chosen_sft_ratio}",
            f"lr {smpo.learning_rate} {smpo.lr_scheduler_type} warmup {smpo.warmup_steps}, "
            f"batch {smpo.per_device_train_batch_size}x{smpo.gradient_accumulation_steps}x{GPUS}, "
            f"epochs {smpo.num_train_epochs}, max_steps {smpo.max_steps}, max_length {smpo.max_length}, "
            f"max_prompt_length {smpo.max_prompt_length}, seed {smpo.seed}, report_to {smpo.report_to}",
        ]
    parser = HaloArgumentParser(
        (entry.SFTScriptArguments, entry.SFTConfig, entry.ModelArguments, entry.ParallelismArguments)
    )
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
    """Render rows with the checkpoint's tokenizer and the harmony template, as the trainer does, and label them with
    the SFT collator's own span rules: each row must train its whole analysis channel and its verdict."""
    import torch  # noqa: PLC0415 - in the Halo image only
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig  # noqa: PLC0415

    from halo.data.completion_spans import (  # noqa: PLC0415
        PADDED_SPAN_POLICY,
        mask_batch_to_completion_spans,
        resolve_span_bounds,
    )
    from halo.data.turn_markers import resolve_eos_token_ids, tokenize_response_template  # noqa: PLC0415

    model = "openai/gpt-oss-safeguard-20b"
    tokenizer = AutoTokenizer.from_pretrained(model)
    tokenizer.chat_template = TEMPLATE.read_text()
    eos = resolve_eos_token_ids(tokenizer, AutoConfig.from_pretrained(model), GenerationConfig.from_pretrained(model))
    marker = tokenize_response_template(MARKER, tokenizer)
    bounds = resolve_span_bounds(tokenizer, marker, eos)
    notes = [f"span bounds under {MARKER!r}: {bounds}; span policy {PADDED_SPAN_POLICY}"]
    for row in rows:
        text = tokenizer.apply_chat_template(row["messages"], tokenize=False, reasoning_effort=row["reasoning_effort"])
        assistant = row["messages"][-1]
        expected = (
            "<|start|>assistant<|channel|>analysis<|message|>" + assistant["thinking"] + "<|end|>"
            "<|start|>assistant<|channel|>final<|message|>" + assistant["content"] + "<|return|>"
        )
        if f"Reasoning: {row['reasoning_effort']}" not in text or not text.endswith(expected):
            raise RuntimeError(f"row {row['id']} does not render as a trained harmony turn:\n{text[-600:]}")
        if row["messages"][0]["role"] == "system" and "<|start|>developer<|message|>" not in text:
            raise RuntimeError(f"row {row['id']}: the policy is not rendered as the developer message")
        ids = torch.tensor([tokenizer(text, add_special_tokens=False)["input_ids"]])
        labels = mask_batch_to_completion_spans(
            {"input_ids": ids, "labels": ids.clone()},
            marker,
            eos,
            False,
            MARKER,
            tokenizer=tokenizer,
            span_bounds=bounds,
        )["labels"][0]
        trained = int((labels != -100).sum())
        answer = len(tokenizer(expected, add_special_tokens=False)["input_ids"])
        if trained < answer:
            raise RuntimeError(
                f"row {row['id']}: the collator trains {trained} tokens, but the analysis channel and verdict hold "
                f"{answer}: the reasoning would not train"
            )
        notes.append(f"{row['id']}: {ids.shape[1]} tokens, {trained} trained (analysis + verdict {answer})")
    return notes


def preference_check(rows: list[dict], max_prompt_length: int, max_length: int) -> list[str]:
    """Every pair rendered and split as Halo's SMPO data path does (`render_preference_row`, the harmony template, the
    row's effort): no pair may be dropped by the empty-reply filter, each reply must render as the analysis channel
    holding its thinking and then its verdict, and no prompt or prompt + reply may exceed the lengths the config cuts
    at. Returns the counts and the longest lengths seen."""
    from transformers import AutoTokenizer  # noqa: PLC0415 - in the Halo image only

    from halo.data.pipeline.preferences import is_empty_reply, render_preference_row  # noqa: PLC0415

    tokenizer = AutoTokenizer.from_pretrained("openai/gpt-oss-safeguard-20b")
    tokenizer.chat_template = TEMPLATE.read_text()
    longest_prompt = longest_pair = 0
    efforts: dict[str, int] = {}
    for row in rows:
        for side in ("chosen", "rejected"):
            if is_empty_reply(row[side][-1]):
                raise RuntimeError(f"pair {row['id']}: its {side} reply is empty, so Halo would drop the pair")
        rendered = render_preference_row(
            {k: row[k] for k in PREFERENCE_COLUMNS}, tokenizer, reasoning_effort_field="reasoning_effort"
        )
        if f"Reasoning: {row['reasoning_effort']}" not in rendered["prompt"]:
            raise RuntimeError(f"pair {row['id']}: the prompt does not carry Reasoning: {row['reasoning_effort']}")
        if "<|start|>developer<|message|>" not in rendered["prompt"]:
            raise RuntimeError(f"pair {row['id']}: the policy is not rendered as the developer message")
        prompt_tokens = len(tokenizer(rendered["prompt"], add_special_tokens=False)["input_ids"])
        longest_prompt = max(longest_prompt, prompt_tokens)
        for side in ("chosen", "rejected"):
            reply = row[side][-1]
            expected = (
                "<|start|>assistant<|channel|>analysis<|message|>" + reply["thinking"] + "<|end|>"
                "<|start|>assistant<|channel|>final<|message|>" + reply["content"] + "<|return|>"
            )
            if rendered[side] != expected:
                raise RuntimeError(f"pair {row['id']}: {side} renders as {rendered[side][:300]!r}")
            reply_tokens = len(tokenizer(rendered[side], add_special_tokens=False)["input_ids"])
            longest_pair = max(longest_pair, prompt_tokens + reply_tokens)
        efforts[row["reasoning_effort"]] = efforts.get(row["reasoning_effort"], 0) + 1
    if longest_prompt > max_prompt_length or longest_pair > max_length:
        raise RuntimeError(
            f"longest prompt {longest_prompt} tokens (cut at {max_prompt_length}), longest prompt + reply "
            f"{longest_pair} (cut at {max_length}): drop the long pairs in smpo_pairs.py"
        )
    return [
        f"{len(rows)} pairs rendered, none empty, by effort {dict(sorted(efforts.items()))}; every reply renders as "
        f"analysis(thinking) + final(verdict); longest prompt {longest_prompt} tokens, longest prompt + reply "
        f"{longest_pair}"
    ]


def offline_grpo_check(rows: list[dict], max_prompt_length: int | None, max_completion_length: int | None) -> list[str]:
    """Validate every Offline GRPO group row as `scripts/training/grpo/offline.py` renders it."""
    from transformers import AutoTokenizer  # noqa: PLC0415 - in the Halo image only

    entry = load_entry_script("offline_grpo")
    tokenizer = AutoTokenizer.from_pretrained("openai/gpt-oss-safeguard-20b")
    tokenizer.chat_template = TEMPLATE.read_text()
    longest_prompt = longest_completion = 0
    total_completions = degenerate = 0
    efforts: dict[str, int] = {}
    for idx, row in enumerate(rows):
        comps, rewards = row["completions"], row["rewards"]
        if len(comps) < 2 or len(comps) != len(rewards):
            raise RuntimeError(f"group {row.get('id', idx)}: {len(comps)} completions vs {len(rewards)} rewards")
        if max(rewards) == min(rewards):
            degenerate += 1
        rendered = entry.render_offline_grpo_row(
            {k: row[k] for k in OFFLINE_GRPO_COLUMNS},
            tokenizer,
            tools_field=None,
            reasoning_effort_field="reasoning_effort",
        )
        if f"Reasoning: {row['reasoning_effort']}" not in rendered["prompt"]:
            raise RuntimeError(f"group {row.get('id', idx)}: prompt missing Reasoning: {row['reasoning_effort']}")
        prompt_tokens = len(tokenizer(rendered["prompt"], add_special_tokens=False)["input_ids"])
        longest_prompt = max(longest_prompt, prompt_tokens)
        for comp_raw, comp_text in zip(comps, rendered["completions"], strict=True):
            reply = comp_raw[-1]
            expected = (
                "<|start|>assistant<|channel|>analysis<|message|>" + reply["thinking"] + "<|end|>"
                "<|start|>assistant<|channel|>final<|message|>" + reply["content"] + "<|return|>"
            )
            if comp_text != expected:
                raise RuntimeError(f"group {row.get('id', idx)}: completion rendered unexpectedly: {comp_text[:250]!r}")
            comp_tokens = len(tokenizer(comp_text, add_special_tokens=False)["input_ids"])
            longest_completion = max(longest_completion, comp_tokens)
            total_completions += 1
        efforts[row["reasoning_effort"]] = efforts.get(row["reasoning_effort"], 0) + 1
    if max_prompt_length and longest_prompt > max_prompt_length:
        raise RuntimeError(f"longest prompt {longest_prompt} > max_prompt_length {max_prompt_length}")
    if max_completion_length and longest_completion > max_completion_length:
        raise RuntimeError(f"longest completion {longest_completion} > max_completion_length {max_completion_length}")
    return [
        f"{len(rows)} groups ({total_completions} completions, {degenerate} degenerate) rendered by effort "
        f"{dict(sorted(efforts.items()))}; longest prompt {longest_prompt}, longest completion {longest_completion}"
    ]


def split_indices_by_group(rows: list[dict], test_rows: int, seed: int = 42) -> tuple[list[int], list[int]]:
    """Item-grouped train/test split so the same `item_id` never leaks across train and eval."""
    import random  # noqa: PLC0415

    if test_rows <= 0:
        return list(range(len(rows))), list(range(min(2, len(rows))))
    groups: dict[str, list[int]] = {}
    for i, row in enumerate(rows):
        key = str(row.get("item_id") or row.get("id") or i)
        groups.setdefault(key, []).append(i)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    test_idx: list[int] = []
    train_idx: list[int] = []
    for k in keys:
        if len(test_idx) < test_rows:
            test_idx.extend(groups[k])
        else:
            train_idx.extend(groups[k])
    if not train_idx:
        raise RuntimeError(f"test_rows={test_rows} left no training rows")
    return sorted(train_idx), sorted(test_idx)


def write_dataset(run: str, test_rows: int, method: str) -> str:
    """The run's rows as a DatasetDict: `test_rows` held out grouped by item_id with seed 42, or, at 0, a two-row
    test split copied from train (for runs that never evaluate)."""
    from datasets import DatasetDict, load_dataset  # noqa: PLC0415 - in the Halo image only

    rows_path = run_dir(run) / "rows.jsonl"
    raw_rows = [json.loads(line) for line in rows_path.read_text(encoding="utf-8").split("\n") if line]
    train_idx, test_idx = split_indices_by_group(raw_rows, test_rows, seed=42)
    rows = load_dataset("json", data_files=str(rows_path), split="train")
    if method == "smpo":
        rows = rows.select_columns(list(PREFERENCE_COLUMNS))
    elif method == "offline_grpo":
        rows = rows.select_columns(list(OFFLINE_GRPO_COLUMNS))
    data = DatasetDict({"train": rows.select(train_idx), "test": rows.select(test_idx)})
    data.save_to_disk(str(run_dir(run) / "dataset"))
    return f"dataset: {len(data['train'])} train rows, {len(data['test'])} test rows, columns {data['train'].column_names}"


def prepare(run: str, overrides_text: str, method: str) -> tuple[Path, list[str]]:
    """Write the run's config, validate it, render its rows (a few of each kind for SFT, every pair for SMPO); the
    notes say what was checked."""
    import yaml  # noqa: PLC0415 - in the Halo image only

    for sub in ("hf/datasets", "tmp"):
        (MNT / sub).mkdir(parents=True, exist_ok=True)
    path = run_dir(run) / "config.yaml"
    config = run_config(run, parse_overrides(overrides_text), method)
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    from halo.data.completion_spans import SpanBounds  # noqa: PLC0415 - in the Halo image only

    if "segment_closer" not in SpanBounds._fields:
        raise RuntimeError(
            f"{HALO}/halo is the image's Halo 1.3.0, not the checkout: the analysis channel would not train"
        )
    notes = ["halo is the checkout's (SpanBounds has segment_closer)", *validate_config(path, method)]
    # "\n" only: str.splitlines also breaks at the U+2028 that a row may hold raw.
    text = (run_dir(run) / "rows.jsonl").read_text(encoding="utf-8")
    rows = [json.loads(line) for line in text.split("\n") if line]
    if method == "smpo":
        notes += preference_check(rows, config["max_prompt_length"], config["max_length"])
        return path, notes
    if method == "offline_grpo":
        notes += offline_grpo_check(rows, config.get("max_prompt_length"), config.get("max_completion_length"))
        return path, notes
    by_kind = {}
    for row in rows:
        by_kind.setdefault((row["reasoning_effort"], row["source"]), row)
    notes += render_check(list(by_kind.values()))
    return path, notes


@app.function(image=halo_image, volumes={str(MNT): volume}, secrets=[hf_secret], cpu=4, memory=16384, timeout=1800)
def check_remote(run: str, overrides: str, method: str) -> list[str]:
    volume.reload()
    _, notes = prepare(run, overrides, method)
    volume.commit()
    return notes


@app.function(
    image=halo_image,
    gpu=f"B200:{GPUS}",
    volumes={str(MNT): volume},
    secrets=[hf_secret],
    timeout=6 * 3600,
)
def train_remote(run: str, overrides: str, test_rows: int, method: str) -> dict:
    volume.reload()
    path, notes = prepare(run, overrides, method)
    notes.append(write_dataset(run, test_rows, method))
    log_path = run_dir(run) / "train.log"
    command = ["torchrun", f"--nproc_per_node={GPUS}", METHODS[method]["script"], str(path)]
    with log_path.open("w") as log:
        process = subprocess.Popen(command, cwd=HALO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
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
        "logged": [logged_metrics(m) for m in LOGGED.findall(log)],
        "checkpoint": str(checkpoints[-1]) if checkpoints else None,
        "checkpoint_files": sorted(p.name for p in checkpoints[-1].iterdir()) if checkpoints else [],
    }


def logged_metrics(text: str) -> dict:
    """A logged metrics dict with its values as floats where they read as numbers."""
    out = {}
    for key, value in ast.literal_eval(text).items():
        try:
            out[key] = float(value)
        except (TypeError, ValueError):
            out[key] = value
    return out


@app.function(image=hub_image, volumes={str(MNT): volume}, secrets=[hf_secret], cpu=8, memory=16384, timeout=4 * 3600)
def push_remote(run: str, repo: str, step: int, revision: str = "main", private: bool = True) -> str:
    from huggingface_hub import HfApi  # noqa: PLC0415 - in the hub image only

    checkpoints = sorted((run_dir(run) / "checkpoints").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    if step:
        checkpoints = [c for c in checkpoints if c.name == f"checkpoint-{step}"]
    if not checkpoints:
        raise RuntimeError(f"run {run} has no checkpoint{f' at step {step}' if step else ''}")
    api = HfApi()
    api.create_repo(repo, private=private, exist_ok=True)
    if revision and revision != "main":
        api.create_branch(repo, branch=revision, repo_type="model", exist_ok=True)
    api.upload_folder(
        repo_id=repo,
        folder_path=str(checkpoints[-1]),
        repo_type="model",
        revision=revision or "main",
        ignore_patterns=[
            "resume_adapter*",
            "resume_adapter/**",
            "optimizer*",
            "scheduler*",
            "rng_state*",
            "log/**",
            ".cache/**",
        ],
    )
    return f"{checkpoints[-1]} -> https://huggingface.co/{repo} (rev={revision or 'main'})"


@app.function(image=halo_image, volumes={str(MNT): volume}, cpu=8, memory=32768, timeout=3600)
def quantize_mxfp4_remote(src_run: str, dst_run: str, step: int = 0) -> dict:
    sys.path.insert(0, str(OPT))
    from quantize_mxfp4 import convert_checkpoint  # noqa: PLC0415

    checkpoints = sorted((run_dir(src_run) / "checkpoints").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    if step:
        checkpoints = [c for c in checkpoints if c.name == f"checkpoint-{step}"]
    if not checkpoints:
        raise RuntimeError(f"run {src_run} has no checkpoint{f' at step {step}' if step else ''}")
    src = checkpoints[-1]
    dst = run_dir(dst_run) / "checkpoints" / src.name
    stats = convert_checkpoint(src, dst, verify=True)
    volume.commit()
    return stats


def upload_rows(run: str, rows: str) -> None:
    source = Path(rows).resolve()
    if not source.is_file():
        raise SystemExit(f"{source} is not a file")
    with volume.batch_upload(force=True) as batch:
        batch.put_file(str(source), f"/runs/{run}/rows.jsonl")


@app.local_entrypoint()
def check(run: str, rows: str, overrides: str = "", method: str = "sft") -> None:
    if method not in METHODS:
        raise SystemExit(f"--method {method}: use one of {sorted(METHODS)}")
    upload_rows(run, rows)
    for note in check_remote.remote(run, overrides, method):
        sys.stdout.write(note + "\n")


@app.local_entrypoint()
def train(run: str, rows: str, overrides: str = "", test_rows: int = 0, method: str = "sft") -> None:
    if method not in METHODS:
        raise SystemExit(f"--method {method}: use one of {sorted(METHODS)}")
    upload_rows(run, rows)
    result = train_remote.remote(run, overrides, test_rows, method)
    out = HERE / "runs" / METHODS[method]["stage"] / run
    out.mkdir(parents=True, exist_ok=True)
    (out / "train-summary.json").write_text(json.dumps(result, indent=2))
    for note in result["notes"]:
        sys.stdout.write(note + "\n")
    sys.stdout.write(f"losses: {result['losses']}\n")
    sys.stdout.write(f"checkpoint: {result['checkpoint']} ({len(result['checkpoint_files'])} files)\n")
    if result["returncode"] != 0:
        raise SystemExit(result["returncode"])


@app.local_entrypoint()
def push(run: str, repo: str, step: int = 0, revision: str = "main", private: bool = True) -> None:
    sys.stdout.write(push_remote.remote(run, repo, step, revision, private) + "\n")


@app.local_entrypoint()
def quantize(src_run: str, dst_run: str, step: int = 0) -> None:
    stats = quantize_mxfp4_remote.remote(src_run, dst_run, step)
    sys.stdout.write(json.dumps(stats, indent=2) + "\n")
