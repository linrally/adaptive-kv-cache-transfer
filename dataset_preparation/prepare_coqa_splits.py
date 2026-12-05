"""Prepare and share CoQA splits directly on Modal, in one file.

From the folder containing this file:
    modal run prepare_coqa_splits.py --smoke   # tiny check, separate output folder
    modal run prepare_coqa_splits.py           # prepare the shared data once

CPU only: this downloads CoQA and the Qwen tokenizer, not model weights.
Each teammate runs this in their own Modal workspace. Later inference jobs
mount that workspace's Volume and read identical, revision-pinned token IDs.
"""

import hashlib
import importlib.metadata
import json
import random
import re
import shutil
import uuid
from pathlib import Path
from types import SimpleNamespace

import modal

# Created in the active Modal workspace. Each teammate gets their own copy.
# The fixed revisions and seed make prepared inputs reproducible across copies.
VOLUME_NAME = "coqa-shared-data"
MOUNT_PATH = Path("/data")
MANIFEST_NAME = "split_and_usage_manifest.json"
DEFAULT_SETTINGS = {
    "seed": 42,
    "fit_conversations": 500,          # fit W,b; first 128 form initial checkpoint
    "validation_conversations": 100,   # choose settings; start answer checks on 20
    "final_conversations": 0,          # 0 = prepare all eligible official-dev data
    "sampled_tokens_per_conversation": 256,  # later cache collector reads this
    "max_tokens": 2048,
}

# Immutable Hugging Face commits, shared by every teammate.
# Do not resolve 'main' independently in each workspace.
DATASET_REVISION = "82e11af842af6c1396f5e9a5c7de260107c50cf1"
TOKENIZER_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"

app = modal.App("prepare-shared-coqa")
shared_volume = modal.Volume.from_name(
    VOLUME_NAME, create_if_missing=True, version=2,
)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("datasets==4.4.1", "transformers==4.57.3", "tokenizers==0.22.2", "jinja2==3.1.6")
    .env({"HF_HOME": "/data/huggingface_cache", "TOKENIZERS_PARALLELISM": "false"})
)

INSTRUCTION = (
    "Answer questions using the passage. Give only a short answer. "
    "If the answer is unavailable, say unknown."
)
SPLIT_FOLDERS = {
    "fit": "01_fit_translator_weights",
    "validate": "02_validate_and_choose_settings",
    "final": "03_final_heldout_evaluation",
}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def write_jsonl(path, rows):
    with path.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def _grouped_turns_to_rows(group):
    """Convert columnar turn fields to CoQA JSON rows."""
    if group is None:
        return []
    if isinstance(group, list):
        # Some datasets versions return a list of row dictionaries directly.
        return [dict(turn) for turn in group]
    keys = list(group)
    turn_count = len(group[keys[0]]) if keys else 0
    if any(len(group[key]) != turn_count for key in keys):
        raise ValueError("Inconsistent lengths in CoQA turn fields")
    return [
        {key: group[key][index] for key in keys}
        for index in range(turn_count)
    ]


def _hf_row_to_conversation(row, fallback_id):
    questions = _grouped_turns_to_rows(row["questions"])
    answers = _grouped_turns_to_rows(row["answers"])
    additional_answers = {
        str(annotator): _grouped_turns_to_rows(turns)
        for annotator, turns in (row.get("additional_answers") or {}).items()
    }
    # Missing extra annotations use turn_id=-1 placeholders in EleutherAI/coqa.
    # Keep only references belonging to real questions before official scoring.
    valid_turn_ids = {question["turn_id"] for question in questions}
    additional_answers = {
        annotator: [answer for answer in references
                    if answer["turn_id"] in valid_turn_ids]
        for annotator, references in additional_answers.items()
    }
    additional_answers = {
        annotator: references for annotator, references in additional_answers.items()
        if references
    }
    return {
        "id": row.get("id") or fallback_id,
        "source": row["source"],
        "story": row["story"],
        "questions": questions,
        "answers": answers,
        "additional_answers": additional_answers,
    }


def download_original_coqa(split, raw_dir, dataset_revision=DATASET_REVISION):
    path = raw_dir / f"coqa-{split}-v1.0.json"
    if not path.exists():
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise RuntimeError(
                "Install the `datasets` package to download CoQA from Hugging Face: "
                "python -m pip install datasets"
            ) from exc
        hf_split = "validation" if split == "dev" else split
        rows = load_dataset(
            "EleutherAI/coqa", split=hf_split, revision=dataset_revision,
        )
        data = {
            "version": "1.0",
            "data": [
                _hf_row_to_conversation(row, f"{split}-{index:05d}")
                for index, row in enumerate(rows)
            ],
        }
        write_json(path, data)
    return json.loads(path.read_text())


def messages_through_turn(conversation, question_index, include_current_answer):
    """Build the conversation prefix, optionally including the current answer."""
    messages = [{"role": "system", "content": INSTRUCTION}]
    answers = {a["turn_id"]: a["input_text"] for a in conversation["answers"]}

    for index, question in enumerate(conversation["questions"][:question_index + 1]):
        content = f"Question: {question['input_text']}"
        if index == 0:
            content = f"Passage:\n{conversation['story']}\n\n{content}"
        messages.append({"role": "user", "content": content})
        if index < question_index or include_current_answer:
            messages.append({
                "role": "assistant",
                "content": answers[question["turn_id"]],
            })
    return messages


def make_records(conversation, tokenizer):
    """Build cache-collection tokens and answer prompts for one conversation."""
    questions = conversation["questions"]
    if not questions:
        return None

    transcript = messages_through_turn(
        conversation, len(questions) - 1, include_current_answer=True,
    )
    transcript_ids = tokenizer.apply_chat_template(
        transcript, tokenize=True, add_generation_prompt=False, enable_thinking=False,
    )
    collection_record = {
        "conversation_id": conversation["id"],
        "input_ids": transcript_ids,
        "position_ids": list(range(len(transcript_ids))),
        "contains_all_reference_answers": True,
    }

    prompts = []
    for index, question in enumerate(questions):
        messages = messages_through_turn(
            conversation, index, include_current_answer=False,
        )
        ids = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, enable_thinking=False,
        )
        prompts.append({
            "conversation_id": conversation["id"],
            "turn_id": question["turn_id"],
            "input_ids": ids,
            "contains_current_reference_answer": False,
        })
    return collection_record, prompts


def choose_conversations(pool, count, tokenizer, max_tokens, seed, min_collection_tokens=256):
    shuffled = list(pool)
    random.Random(seed).shuffle(shuffled)
    selected = []
    skipped = 0
    for conversation in shuffled:
        records = make_records(conversation, tokenizer)
        if records is None:
            skipped += 1
            continue
        collection, prompts = records
        lengths = [len(collection["input_ids"])] + [len(p["input_ids"]) for p in prompts]
        if min(lengths) < 2 or max(lengths) > max_tokens or lengths[0] < min_collection_tokens:
            skipped += 1
            continue
        selected.append((conversation, collection, prompts))
        if count is not None and len(selected) == count:
            return selected, skipped
    if count is None and selected:
        return selected, skipped
    raise ValueError(f"Requested {count} eligible conversations; found {len(selected)}")


def prepare_split_files(output, settings, dataset_revision, tokenizer_revision):
    # Ordinary Python helpers and the Modal job live in this SAME source file.
    # Only split 01 fits regression weights; splits 02/03 hide current answers
    # in answer-generation inputs. Full transcripts are cache-collection inputs.
    args = SimpleNamespace(
        output=output,
        dataset_revision=dataset_revision,
        tokenizer_revision=tokenizer_revision,
        **settings,
    )
    from transformers import AutoTokenizer

    root = args.output
    raw_dir = root / "00_original_coqa_downloads"
    raw_dir.mkdir(parents=True, exist_ok=True)
    original_train = download_original_coqa("train", raw_dir, args.dataset_revision)
    original_dev = download_original_coqa("dev", raw_dir, args.dataset_revision)
    tokenizer = AutoTokenizer.from_pretrained(
        "Qwen/Qwen3-0.6B", revision=args.tokenizer_revision,
    )

    train_conversations = list(original_train["data"])
    random.Random(args.seed).shuffle(train_conversations)
    boundary = int(0.8 * len(train_conversations))
    pools = {
        "fit": train_conversations[:boundary],
        "validate": train_conversations[boundary:],
        "final": original_dev["data"],
    }
    counts = {
        "fit": args.fit_conversations,
        "validate": args.validation_conversations,
        "final": args.final_conversations or None,
    }
    selected_ids = {}
    manifest = {
        "seed": args.seed,
        "max_tokens": args.max_tokens,
        "dataset": "EleutherAI/coqa (Hugging Face; train and validation splits)",
        "dataset_revision": args.dataset_revision,
        "dataset_conversion_note": "Restored to original CoQA conversation shape, including IDs and additional answer references.",
        "tokenizer": "Qwen/Qwen3-0.6B",
        "tokenizer_revision_requested": args.tokenizer_revision,
        "tokenizer_revision_resolved": tokenizer.init_kwargs.get("_commit_hash"),
        "instruction": INSTRUCTION,
        "fit_token_samples_per_conversation": args.sampled_tokens_per_conversation,
        "experiment_settings": {
            "source_model": "Qwen/Qwen3-0.6B",
            "target_model": "Qwen/Qwen3-1.7B",
            "initial_fit_conversations": 128,
            "target_fit_conversations": args.fit_conversations,
            "cache_validation_conversations": args.validation_conversations,
            "answer_validation_conversations": 20,
            "initial_final_evaluation_conversations": 100,
            "sampled_positions_per_conversation": args.sampled_tokens_per_conversation,
            "selected_source_layers": 2,
            "ridge_lambda": 0.01,
            "max_new_tokens": 32,
            "precision": {"models": "bfloat16", "regression": "float32"},
        },
        "length_policy": "Retain whole conversations whose full transcript and all question prompts fit max_tokens; report exclusions.",
        "evaluation_handoff": "all prompt tokens except final token",
        "execution_budget_defaults": {
            "initial_fit_conversation_limit": 128,
            "fit_conversation_target": args.fit_conversations,
            "validation_answer_conversation_limit": 20,
            "initial_final_answer_conversation_limit": 100,
            "mapper_k_values": [2],
            "expand_final_only_after_cost_projection": True,
            "note": "These are execution defaults, not an enforced spending cap.",
        },
        "splits": {},
    }

    for index, split in enumerate(("fit", "validate", "final")):
        selected, skipped = choose_conversations(
            pools[split], counts[split], tokenizer, args.max_tokens, args.seed + index,
            min_collection_tokens=(0 if split == "final" else args.sampled_tokens_per_conversation),
        )
        folder = root / SPLIT_FOLDERS[split]
        folder.mkdir()
        conversations = [item[0] for item in selected]
        selected_ids[split] = {item["id"] for item in conversations}

        reference_json = dict(original_dev if split == "final" else original_train)
        reference_json["data"] = conversations
        write_json(folder / "reference_conversations_for_scoring.json", reference_json)

        if split in ("fit", "validate"):
            write_jsonl(folder / "cache_collection_inputs_with_all_answers.jsonl", [
                item[1] for item in selected
            ])

        if split in ("validate", "final"):
            write_jsonl(folder / "answer_prompts_current_answer_hidden.jsonl", [
                prompt for item in selected for prompt in item[2]
            ])

        manifest["splits"][split] = {
            "folder": folder.name,
            "official_source": "dev" if split == "final" else "train",
            "use": {
                "fit": "Fit translator W,b. No answer generation required.",
                "validate": "Select source layers/settings; measure cache error and answer F1. Do not fit final-map coefficients here.",
                "final": "Evaluate frozen methods once. No fitting or settings selection.",
            }[split],
            "conversation_ids": [c["id"] for c in conversations],
            "conversation_count": len(conversations),
            "available_source_conversations": len(pools[split]),
            "requested_conversation_count": counts[split],
            "question_count": sum(len(c["questions"]) for c in conversations),
            "paired_cache_row_count": (
                len(conversations) * args.sampled_tokens_per_conversation
                if split != "final" else 0
            ),
            "scanned_ineligible_conversations": skipped,
            "cache_collection_input_tokens": (
                sum(len(item[1]["input_ids"]) for item in selected)
                if split != "final" else 0
            ),
        }

    assert selected_ids["fit"].isdisjoint(selected_ids["validate"])
    assert selected_ids["fit"].isdisjoint(selected_ids["final"])
    assert selected_ids["validate"].isdisjoint(selected_ids["final"])
    for folder in (root / name for name in SPLIT_FOLDERS.values()):
        for path in sorted(folder.glob("*.json*")):
            manifest.setdefault("file_sha256", {})[str(path.relative_to(root))] = (
                hashlib.sha256(path.read_bytes()).hexdigest()
            )
    write_json(root / "split_and_usage_manifest.json", manifest)
    return manifest


def summarize(manifest, output, reused):
    return {
        "status": "reused existing split files" if reused else "prepared and saved",
        "volume_name": VOLUME_NAME,
        "data_directory": str(output),
        "manifest": str(output / MANIFEST_NAME),
        "dataset_revision": manifest["dataset_revision"],
        "tokenizer_revision": manifest["tokenizer_revision_requested"],
        # Compare this value across teammates after FULL runs (not smoke runs).
        "split_fingerprint": split_fingerprint(manifest),
        "splits": {
            name: {
                "folder": info["folder"],
                "conversations": info["conversation_count"],
                "questions": info["question_count"],
                "skipped_during_selection": info["scanned_ineligible_conversations"],
            }
            for name, info in manifest["splits"].items()
        },
    }



def split_fingerprint(manifest):
    # Covers exact contents of all selected reference and token-input files.
    # Excludes workspace-specific storage metadata and the manifest itself.
    hashes = manifest["file_sha256"]
    if not hashes:
        raise RuntimeError("No prepared file hashes found in the manifest")
    encoded = json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def verify_pinned_revisions(manifest):
    actual = (
        manifest.get("dataset_revision"),
        manifest.get("tokenizer_revision_requested"),
    )
    if actual != (DATASET_REVISION, TOKENIZER_REVISION):
        raise RuntimeError(
            "Existing data use different dataset/tokenizer revisions. "
            "They were not changed. Use --name coqa_pinned_v1 to prepare a "
            "new version, or inspect the existing manifest first."
        )
    recorded = manifest.get("split_fingerprint")
    if recorded is not None and recorded != split_fingerprint(manifest):
        raise RuntimeError("Manifest fingerprint does not match its file hashes")


def verify_prepared_files(output, manifest):
    for relative_path, expected in manifest["file_sha256"].items():
        path = output / relative_path
        if not path.is_file():
            raise RuntimeError(f"Prepared file is missing: {path}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Prepared file checksum differs: {path}")


# NO gpu=... 
@app.function(
    image=image,
    cpu=2,
    memory=8192,
    timeout=3600,
    max_containers=1,
    volumes={"/data": shared_volume},
)
def prepare(name: str = "coqa_shared_v1", smoke: bool = False):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("Use letters, numbers, underscores, or hyphens in --name")

    settings = dict(DEFAULT_SETTINGS)
    if smoke:
        # Tiny preparation check; cannot overwrite the real experimental split.
        settings.update(
            fit_conversations=4, validation_conversations=2,
            final_conversations=2, sampled_tokens_per_conversation=32,
        )
    shared_volume.reload()
    output = MOUNT_PATH / (name + "_smoke" if smoke else name)
    manifest_path = output / MANIFEST_NAME

    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("preparation_request") != settings:
            raise RuntimeError(
                "This data version was prepared with different settings. "
                "Read its manifest or use a new --name; existing splits stay unchanged."
            )
        # Check revisions even on the early-return path; do not silently reuse
        # data made with another version just because its files still exist.
        verify_pinned_revisions(manifest)
        verify_prepared_files(output, manifest)
        if "split_fingerprint" not in manifest:
            manifest["split_fingerprint"] = split_fingerprint(manifest)
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
            shared_volume.commit()
        return summarize(manifest, output, reused=True)
    if output.exists():
        raise RuntimeError(
            f"{output} exists without a completed manifest. Use a new --name."
        )

    # Every workspace downloads these SAME immutable versions.
    dataset_revision = DATASET_REVISION
    tokenizer_revision = TOKENIZER_REVISION

    staging = MOUNT_PATH / ("preparing_" + name + "_" + uuid.uuid4().hex)
    try:
        manifest = prepare_split_files(
            staging, settings, dataset_revision, tokenizer_revision,
        )
        manifest["preparation_request"] = settings
        manifest["modal_storage"] = {
            "volume_name": VOLUME_NAME,
            "data_directory": str(output),
        }
        manifest["preparation_environment"] = {
            package: importlib.metadata.version(package)
            for package in ("datasets", "transformers", "tokenizers", "jinja2")
        }
        manifest["split_fingerprint"] = split_fingerprint(manifest)
        (staging / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2) + "\n")
        verify_pinned_revisions(manifest)
        verify_prepared_files(staging, manifest)
        if output.exists():
            raise RuntimeError("Output appeared during preparation; not overwriting it")
        staging.rename(output)
        shared_volume.commit()
    except Exception:
        # Only remove this call's unpublished temporary directory.
        if staging.exists():
            shutil.rmtree(staging)
        raise

    return summarize(manifest, output, reused=False)


# Modal handles CLI arguments. Do not invoke this file with ordinary python.
@app.local_entrypoint()
def main(smoke: bool = False, name: str = "coqa_shared_v1"):
    print(json.dumps(prepare.remote(name=name, smoke=smoke), indent=2))
