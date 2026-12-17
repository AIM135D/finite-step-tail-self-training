"""Join the fixed inputs, freeze Qwen token IDs, and build the six-block design."""
from argparse import ArgumentParser
from dataclasses import dataclass
from difflib import SequenceMatcher
from hashlib import sha1, sha256
from itertools import combinations
from math import exp
from pathlib import Path
import json
import os
import re
import unicodedata

BANK_SHA = "55e52c7725a77d7533f2c887058a29bd6acad79b80458a1886ced09a17541c0a"
LABEL_SHA = "af5e68a683b2e593aafab4415db27f0f4d93985629c1e286f0eb8601af1d9424"
WEIGHT_SHA = "08faf1e950173bb44c11d26df28c55da7237dc55c77dbc1cbae4a5d7584540d9"
REVISION = "aafeb0fc6f22cbf0eaeed126eff8be45b0360a35"
CANDIDATE_SHA = "3455a3b29ceb1e95e50fe643e8e42b10e5afb7c06871f3b11366ba84ac596c82"
BLOCK_IDS = ("D1", "D2", "H1", "H2", "H3", "H4")
MODEL_BLOBS = {
    "config.json": "b587b103115ad5ac4fcb45e56564108d23711bee",
    "generation_config.json": "89c962bc8bbadd4c2dee288c026486001ca6e785",
    "tokenizer.json": "443909a61d429dff23010e5bddd28ff530edda00",
    "tokenizer_config.json": "2c722710e1e87b1affe215eef769b4f8fb2d5316",
    "vocab.json": "4783fe10ac3adce15ac8f358ef5462739852c569",
    "merges.txt": "20024bfe7c83998e9aeaf98a0cd6a2ce6306c2f0",
}
MAX_SEQUENCE = 512
MAX_BLOCK = 6400


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    checksum = sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def text_sha(text):
    return sha256(text.encode("utf-8")).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def atomic_output(path, value, replace=False):
    path = Path(path)
    if not replace:
        require(not path.exists(), f"Output already exists: {path}")
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        f.write(json_bytes(value))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def verify_model(directory, weights=False):
    directory = Path(directory).resolve()
    hashes = {}
    for name, expected in MODEL_BLOBS.items():
        raw = (directory / name).read_bytes()
        blob = sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
        require(blob == expected, f"Nonofficial Qwen file {name}: {blob}")
        hashes[name] = sha256(raw).hexdigest()
    # A local extra HF chat template overrides tokenizer_config.json.
    require(not (directory / "chat_template.jinja").exists()
            and not (directory / "chat_templates").exists(), "Unexpected local chat template override.")
    if weights:
        weight = directory / "model.safetensors"
        require(weight.stat().st_size == 3087467144 and digest(weight) == WEIGHT_SHA,
                "The BF16 safetensors did not match the official 1.54B checkpoint.")
        require(not (directory / "model.safetensors.index.json").exists(), "Unexpected model shard index.")
        hashes[weight.name] = WEIGHT_SHA
    return hashes


def canonical_prompt(question):
    return " ".join(unicodedata.normalize("NFKC", question).split())


def _jsonl(path, expected):
    raw = Path(path).read_bytes()
    require(sha256(raw).hexdigest() == expected, f"Input hash mismatch: {path}")
    return [json.loads(line) for line in raw.splitlines()]


def read_joined(bank, labels):
    source, graded = _jsonl(bank, BANK_SHA), _jsonl(labels, LABEL_SHA)
    require(len(source) == len(graded) == 576, "Frozen bank/label row count changed.")
    questions = {}
    total = 0
    for item, rating in zip(source, graded, strict=True):
        row = item["row"]
        require(type(row) is int and row == rating["row"] and row not in questions,
                f"Bank/label row identity mismatch: {row}.")
        responses = item["responses"]
        sha_keys = [reply["normalized_sha256"] for reply in responses]
        label_keys = [reply["response_sha256"] for reply in rating["responses"]]
        require(sha_keys == label_keys and len(sha_keys) == len(set(sha_keys)),
                f"Bank/label response identity mismatch at row {row}.")
        total += len(responses)
        questions[row] = (item, dict(zip(sha_keys, rating["responses"], strict=True)))
    require(total == 4796, "Frozen bank response count changed.")
    return questions


def load_tokenizer(directory):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(directory), local_files_only=True, trust_remote_code=False)
    require(tokenizer.chat_template and tokenizer.eos_token == "<|im_end|>"
            and tokenizer.eos_token_id == 151645, "Official Qwen assistant end token/template required.")
    return tokenizer


def prompt_ids(tokenizer, question):
    tokens = tokenizer.apply_chat_template(
        [{"role": "user", "content": question}], tokenize=True, add_generation_prompt=True,
        return_dict=False,
    )
    require(isinstance(tokens, list) and all(type(token) is int for token in tokens) and len(tokens) > 0,
            "Expected one unpadded prompt token prefix from the official template.")
    return tuple(tokens)


def response_ids(tokenizer, reply):
    tokens = tokenizer.encode(reply, add_special_tokens=False)
    if not tokens or not set(tokens).isdisjoint(tokenizer.all_special_ids):
        return None
    return (*tokens, tokenizer.eos_token_id)


@dataclass(frozen=True)
class Sequence:
    response_sha: str
    prompt: tuple[int, ...]
    reply: tuple[int, ...]

    @property
    def length(self):
        return len(self.prompt) + len(self.reply)

    def summary(self):
        return {
            "normalized_sha256": self.response_sha,
            "reply_tokens_including_eos": len(self.reply),
            "full_tokens": self.length,
            "causal_input_tokens": self.length - 1,
            "first_prediction_position": len(self.prompt) - 1,
            "token_ids_sha256": sha256(json_bytes([self.prompt, self.reply])).hexdigest(),
        }


def choose_five(candidates):
    groups = (
        group for group in combinations(candidates, 5)
        if 2 <= sum(correct for _, correct in group) <= 3
        and len({sequence.reply for sequence, _ in group}) == 5
    )

    def key(group):
        lengths = [len(sequence.reply) for sequence, _ in group]
        hashes = tuple(sorted(sequence.response_sha for sequence, _ in group))
        return max(lengths) - min(lengths), max(lengths), hashes

    return min(groups, key=key, default=None)


def split_hash(row, prompt_sha):
    return text_sha(f"rsi-v03-split:{row}:{prompt_sha}")


def rank_key(reply_sha, correct):
    return correct, text_sha(f"rsi-v03-rank:{reply_sha}")


def select_banks(questions, tokenizer, model_hashes, exclusions):
    order = []
    for row, (item, _) in questions.items():
        prompt_sha = text_sha(canonical_prompt(item["question"]))
        order.append((split_hash(row, prompt_sha), row, prompt_sha))
    blocks = []
    rejections = []
    seen_prompts = set()
    seen_replies = set()
    eligible = []
    for _, row, prompt_sha in sorted(order):
        if row in exclusions:
            rejections.append({"row": row, "reason": "registered_pre_fit_exclusion"})
            continue
        item, labels = questions[row]
        if prompt_sha in seen_prompts:
            rejections.append({"row": row, "reason": "duplicate_canonical_prompt"})
            continue
        seen_prompts.add(prompt_sha)
        verdicts = [x["verdict"] for x in labels.values()]
        if min(verdicts.count("incorrect"), verdicts.count("correct")) < 2:
            rejections.append({"row": row, "reason": "insufficient_verified_classes"})
            continue
        prefix = prompt_ids(tokenizer, item["question"])
        candidates = []
        excluded_candidates = []
        for reply in item["responses"]:
            response_sha = reply["normalized_sha256"]
            verdict = labels[response_sha]["verdict"]
            ids = response_ids(tokenizer, reply["response"])
            if verdict in ("correct", "incorrect") and ids and len(prefix) + len(ids) <= MAX_SEQUENCE:
                candidates.append((Sequence(response_sha, prefix, ids), verdict == "correct"))
            else:
                excluded_candidates.append({"response_sha": response_sha, "verdict": verdict,
                                            "full_tokens": len(prefix) + len(ids) if ids else None})
        five = choose_five(candidates)
        if five is None:
            rejections.append({"row": row, "reason": "no_eligible_unique_five",
                               "excluded_candidates": excluded_candidates})
            continue
        responses = []
        for index, (sequence, correct) in enumerate(sorted(five, key=lambda pair: rank_key(pair[0].response_sha, pair[1]))):
            score = index / 4
            responses.append({**sequence.summary(), "verdict": "correct" if correct else "incorrect",
                              "score": score, "weight": exp(score)})
        eligible.append(
            {"row": row, "canonical_prompt_sha256": prompt_sha, "prompt_tokens": len(prefix),
             "responses": responses, "excluded_candidates": excluded_candidates,
             "full_tokens": sum(r["full_tokens"] for r in responses)}
        )

    available = iter(eligible)
    for block_id in BLOCK_IDS:
        banks = []
        tokens = 0
        while len(banks) < 6:
            bank = next(available, None)
            require(bank is not None, f"Insufficient frozen eligible banks at {block_id}.")
            if tokens + bank["full_tokens"] > MAX_BLOCK:
                rejections.append({"row": bank["row"], "reason": "over_block_token_budget", "block": block_id})
                continue
            response_shas = {entry["normalized_sha256"] for entry in bank["responses"]}
            require(seen_replies.isdisjoint(response_shas), f"Repeated response across selected questions: row {bank['row']}.")
            seen_replies.update(response_shas)
            bank["pool_size"] = (4, 8, 16)[len(banks) // 2]
            tokens += bank["full_tokens"]
            banks.append(bank)
        blocks.append({"id": block_id, "split": "development" if block_id[0] == "D" else "heldout",
                       "full_tokens": tokens, "banks": banks})

    selected = [(block["split"], bank["row"]) for block in blocks for bank in block["banks"]]
    near = []
    for (split_a, row_a), (split_b, row_b) in combinations(selected, 2):
        if split_a == split_b:
            continue
        left, right = [re.sub(r"\d+(?:\.\d+)?", "#", canonical_prompt(questions[row][0]["question"])).casefold()
                       for row in (row_a, row_b)]
        similarity = SequenceMatcher(None, left, right, autojunk=False).ratio()
        if similarity >= .85:
            near.append({"rows": [row_a, row_b], "digit_masked_character_similarity": similarity})
    return {
        "schema": "rsi-v03-e2-bank-selection-v1", "candidate_sha256": CANDIDATE_SHA,
        "bank_sha256": BANK_SHA, "labels_sha256": LABEL_SHA, "revision": REVISION,
        "model_metadata_hashes": model_hashes,
        "chat_template_sha256": text_sha(tokenizer.chat_template),
        "assistant_eos_id": tokenizer.eos_token_id, "prompt_scoring": False,
        "exclusions": sorted(exclusions), "eligible_question_count": len(eligible),
        "pre_fit_cross_split_near_duplicates_for_review": near, "rejections": rejections,
        "blocks": blocks,
    }


def check_selection(selection, questions, tokenizer, metadata_hashes):
    require(selection["schema"] == "rsi-v03-e2-bank-selection-v1", "Unknown bank selection schema.")
    require(selection["model_metadata_hashes"] == metadata_hashes
            and selection["chat_template_sha256"] == text_sha(tokenizer.chat_template),
            "Frozen selection and local tokenizer/config differ.")
    frozen = select_banks(questions, tokenizer, metadata_hashes, set(selection["exclusions"]))
    require(frozen == selection, "The frozen bank manifest differs from deterministic re-derivation.")


def encode_block(block, questions, tokenizer):
    result = []
    for bank in block["banks"]:
        item, _ = questions[bank["row"]]
        prefix = prompt_ids(tokenizer, item["question"])
        raw = {entry["normalized_sha256"]: entry["response"] for entry in item["responses"]}
        sequences = []
        for record in bank["responses"]:
            key = record["normalized_sha256"]
            reply = response_ids(tokenizer, raw[key])
            require(reply is not None and reply[-1] == tokenizer.eos_token_id, "Completion EOS check failed.")
            sequence = Sequence(key, prefix, reply)
            require(all(record[name] == value for name, value in sequence.summary().items()),
                    f"Token binding changed for response {key}.")
            sequences.append(sequence)
        result.append(sequences)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--exclude-rows", type=Path, help="Previously approved pre-fit row exclusion array")
    args = parser.parse_args()
    exclusions = set(read_json(args.exclude_rows)) if args.exclude_rows else set()
    questions = read_joined(args.bank, args.labels)
    require(exclusions <= questions.keys(), "Exclusion includes a row outside the original bank.")
    selection = select_banks(questions, load_tokenizer(args.model), verify_model(args.model), exclusions)
    atomic_output(args.output, selection)
    print(json.dumps({"path": str(args.output), "sha256": digest(args.output),
                      "blocks": [block["full_tokens"] for block in selection["blocks"]],
                      "near_duplicate_pairs": selection["pre_fit_cross_split_near_duplicates_for_review"]}), flush=True)


if __name__ == "__main__":
    main()
