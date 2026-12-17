"""Regrade a pinned pool of complete replies on the official math benchmarks."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from importlib.metadata import version
import json
import logging
from os import environ
from pathlib import Path
import re
from subprocess import TimeoutExpired, run
import sys
import unicodedata


VERIFIER = Path("D:/Projects/RSI_Rebuild_20261205_ResponseBank/install_math_verify.py")
SETTINGS = {"extraction_mode": "first_match", "fallback_mode": "no_fallback",
            "parsing_timeout": None, "raise_on_error": True}
BENCHMARKS = {
    "gsm8k": ("question", 1319, "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"),
    "math500": ("problem", 500, "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132"),
}
MAX_SOURCE_REPLIES = 24
MAX_CHARACTERS = 5500


def digest(blob):
    return sha256(blob).hexdigest()


def verified(path, expected):
    blob = Path(path).read_bytes()
    if digest(blob) != expected:
        raise ValueError(f"Unverified bytes at {path}")
    return blob


def normalized(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def bench_file(source, key):
    question_key, count, checksum = BENCHMARKS[key]
    original = [json.loads(line) for line in verified(source, checksum).splitlines()]
    if len(original) != count or count != len({normalized(row[question_key]) for row in original}):
        raise ValueError(f"Benchmark {key} has changed or has duplicate question text")
    return [{
        "benchmark": key, "row": i, "question": row[question_key],
        "gold": row["answer"].rsplit("####", 1)[-1].strip(),
        "qid": f"{key}:{i}", "question_sha256": digest(normalized(row[question_key]).encode("utf-8")),
    } for i, row in enumerate(original)]


def uts_rollouts(raw, manifest) -> Iterator[tuple[int, str, bool, dict, str]]:
    for line in raw.splitlines():
        row = json.loads(line)
        if row["task"] != manifest["task"] or row["model_slug"] != manifest["model_slug"]:
            raise ValueError("Public UT source has changed task or model")
        if not isinstance(row["instance_id"], int) or not (len(row["all_traces"]) == len(row["truncated"]) == row["K"]):
            raise ValueError("An upstream path has no source row or complete stop status")
        for slot, (text, cut) in enumerate(zip(row["all_traces"], row["truncated"], strict=True)):
            if not isinstance(cut, bool):
                raise ValueError("Missing boolean stopping flag")
            yield row["instance_id"], text, cut, {"seed": row["seed"], "slot": slot}, str(row["gold_answer"])


def moda_rollouts(raw, bench) -> Iterator[tuple[int, str, bool, dict, str]]:
    doc = json.loads(raw)
    # Exact text joins avoid assuming arbitrary prompts are in original order.
    index = {normalized(row["question"]): row["row"] for row in bench}
    seen = set()
    suffix = "\nLet's think step by step.\nAnswer:"
    for i, row in enumerate(doc["details"]):
        prompt = row["prompt"]
        if not prompt.startswith("Question: ") or not prompt.endswith(suffix):
            raise ValueError("Unknown upstream GSM8K prompt wrapper")
        original = index.get(normalized(prompt[len("Question: "):-len(suffix)]))
        if original is None or original in seen:
            raise ValueError(f"Could not uniquely join upstream GSM8K prompt at {i}")
        seen.add(original)
        count = len(row["raw_generations"])
        stopped = row.get("truncated", row["metrics"].get("truncated"))
        if isinstance(stopped, list) and len(stopped) == count and all(type(v) is bool for v in stopped):
            flags = stopped
        else:
            trunc_count = row["metrics"].get("truncation_count", row["metrics"].get("num_truncated"))
            if trunc_count is None:
                trunc_rate = stopped if type(stopped) in (float, int) else row["metrics"].get("truncation_rate")
                trunc_count = 0 if type(trunc_rate) in (float, int) and trunc_rate == 0 else None
            if type(trunc_count) not in (int, float) or trunc_count != 0:
                # Per-row completeness must be documented for every included reply.
                continue
            flags = [False] * count
        if count != 10:
            raise ValueError("A MODA record does not have all ten responses")
        _, separator, source_answer = row["groundtruth_answer"].rpartition("####")
        if not separator or not source_answer.strip():
            raise ValueError("Upstream GSM8K reference is missing its verified final-answer delimiter")
        for slot, (text, cut) in enumerate(zip(row["raw_generations"], flags, strict=True)):
            yield original, text, cut, {"upstream_row": i, "slot": slot}, source_answer.strip()


def math_rollouts(raw) -> Iterator[tuple[int, str, bool, dict, str]]:
    for line in raw.splitlines():
        row = json.loads(line)
        if type(row["complete"]) is not bool:
            raise ValueError("Complete-reply status required")
        provenance = {key: row[key] for key in ("upstream_problem", "slot", "seed", "run", "model_id")}
        yield row["index"], row["response"], not row["complete"], provenance, row["source_gold"]


def load_candidates(config, rows):
    banks = {name: [dict(row, responses={}) for row in corpus] for name, corpus in rows.items()}
    metadata = []
    for origin in config["rollout_sources"]:
        name, path = origin["benchmark"], Path(origin["path"])
        raw = verified(path, origin["sha256"])
        corpus = banks[name]
        if origin["format"] == "uts":
            candidates = uts_rollouts(raw, origin)
        elif origin["format"] == "moda" and name == "gsm8k":
            candidates = moda_rollouts(raw, corpus)
        elif origin["format"] == "math_rollouts" and name == "math500":
            candidates = math_rollouts(raw)
        else:
            raise ValueError(f"Unsupported response source {origin['format']}")
        size, skip = 0, Counter()
        seen = set()
        for number, text, cut, info, supplied_gold in candidates:
            size += 1
            if not 0 <= number < len(corpus):
                raise ValueError("Upstream problem index is outside the canonical benchmark")
            seen.add(number)
            row = corpus[number]
            row.setdefault("provided_gold", set()).add(supplied_gold)
            if cut or not isinstance(text, str) or not text.strip():
                skip["empty_or_truncated"] += 1
                continue
            if len(text) > MAX_CHARACTERS or any(m in text for m in ("<extra_0>", "\x00")):
                skip["outside_fixed_text_bounds"] += 1
                continue
            key = digest(normalized(text).encode("utf-8"))
            if key in row["responses"]:
                skip["duplicate_normalized_text"] += 1
                continue
            row["responses"][key] = {"response": text, "response_id": key, "source": origin["id"], **info}
        metadata.append({"source": origin["id"], "benchmark": name, "sha256": origin["sha256"],
                         "rows_with_recorded_completions": len(seen), "raw_responses": size, "excluded": skip})
    return banks, metadata


def worker():
    if version("math-verify") != "0.9.0":
        raise ValueError("This study uses the verified Math-Verify 0.9.0 environment")
    normalizer = Path(environ.get("RSI_MATH_VERIFY_NORMALIZER", str(VERIFIER)))
    if normalizer.name != "install_math_verify.py" or digest(normalizer.read_bytes()) != "e9fb0b9bd0272b39699fdadb5f9a91e49dbbe858307375b64994fb5c0d4d59d1":
        raise ValueError("Study's terminal-answer normalization byte check failed")
    sys.path.insert(0, str(normalizer.parent))
    from install_math_verify import normalize_terminal_answer
    from math_verify import parse, verify

    logging.getLogger("math_verify").setLevel(logging.ERROR)
    records = []
    for row in json.load(sys.stdin):
        need = parse(r"\boxed{" + row["gold"] + "}", **SETTINGS)
        if not need:
            raise ValueError(f"Unparsed reference for {row['qid']}")
        source_conflict = False
        for other in row["provided_gold"]:
            if other != row["gold"]:
                try:
                    actual = parse(r"\boxed{" + other + "}", **SETTINGS)
                    source_conflict = not actual or not verify(need, actual, timeout_seconds=None, raise_on_error=True)
                except Exception:
                    source_conflict = True
            if source_conflict:
                break
        verdicts = []
        for reply in row["responses"]:
            if source_conflict:
                verdicts.append({"response_id": reply["response_id"], "verdict": "upstream_gold_conflict"})
                continue
            try:
                prediction = parse(normalize_terminal_answer(reply["response"]), **SETTINGS)
                correct = prediction and verify(need, prediction, timeout_seconds=None, raise_on_error=True)
                verdict = "correct" if correct else "incorrect" if prediction else "unparsed"
            except Exception:
                verdict = "verifier_error"
            verdicts.append({"response_id": reply["response_id"], "verdict": verdict})
        records.append({"qid": row["qid"], "responses": verdicts})
    json.dump(records, sys.stdout, ensure_ascii=True)


def evaluate(rows):
    cmd = [sys.executable, "-I", "-B", str(Path(__file__).resolve()), "--worker"]
    try:
        result = run(cmd, input=json.dumps(rows, ensure_ascii=True).encode("ascii"), capture_output=True,
                     timeout=75, check=True)
    except TimeoutExpired:
        if len(rows) > 1:
            middle = len(rows) // 2
            return evaluate(rows[:middle]) + evaluate(rows[middle:])
        row, = rows
        return [{"qid": row["qid"], "responses": [
            {"response_id": r["response_id"], "verdict": "timeout"} for r in row["responses"]]}]
    except Exception as exc:
        details = getattr(exc, "stderr", b"").decode("utf-8", "replace")[-1200:]
        raise RuntimeError(f"Math-Verify worker did not finish: {details}") from exc
    return json.loads(result.stdout)


def pick(row, labels):
    ids = [reply["response_id"] for reply in row["responses"]]
    if row["qid"] != labels["qid"] or ids != [verdict["response_id"] for verdict in labels["responses"]]:
        raise ValueError("The label worker changed candidate identity or order")
    graded = defaultdict(list)
    for reply, verdict in zip(row["responses"], labels["responses"], strict=True):
        graded[verdict["verdict"]].append({**reply, "verdict": verdict["verdict"]})
    successes, failures = graded["correct"], graded["incorrect"]
    if len(successes) >= 2 and len(failures) >= 2 and len(successes) + len(failures) >= 5:
        extras = [*successes[2:], *failures[2:]]
        return sorted([*successes[:2], *failures[:2], min(extras, key=lambda x: x["response_id"])],
                      key=lambda x: x["response_id"]), {key: len(group) for key, group in graded.items()}
    return None, {key: len(group) for key, group in graded.items()}


def main(config_path, output):
    if output.drive.casefold() != "d:":
        raise ValueError("Public response assets and logs belong to the workstation data drive")
    config_blob = config_path.read_bytes()
    config = json.loads(config_blob)
    canonical = {key: bench_file(config["benchmarks"][key], key) for key in BENCHMARKS}
    source_banks, metadata = load_candidates(config, canonical)
    candidates = []
    for rows in source_banks.values():
        for row in rows:
            unique = row["responses"]
            prefix = sorted(unique)[:MAX_SOURCE_REPLIES]
            row["source_eligible_before_subsample"] = len(unique)
            row["responses"] = [unique[key] for key in prefix]
            row["provided_gold"] = sorted(row.get("provided_gold", []))
            candidates.append(row)
    output.mkdir(parents=True)
    status = {}
    steps = [candidates[i:i + 12] for i in range(0, len(candidates), 12)]
    with ThreadPoolExecutor(max_workers=3) as engine, (
        output / "bound-banks.jsonl"
    ).open("x", encoding="utf-8") as selected, (output / "row-audit.jsonl").open("x", encoding="utf-8") as audit:
        for before, after in zip(steps, engine.map(evaluate, steps), strict=True):
            for row, labels in zip(before, after, strict=True):
                five, counts = pick(row, labels)
                base = {k: row[k] for k in ("qid", "benchmark", "row", "question_sha256")}
                tally = status.setdefault(row["benchmark"], Counter())
                evaluated = sum(counts.get(key, 0) for key in ("correct", "incorrect", "unparsed", "verifier_error"))
                tally.update({"registered_questions": 1, "with_generated_text": bool(row["responses"]),
                              "responses_regraded": evaluated, "eligible_five": five is not None,
                              "upstream_gold_conflict": counts.get("upstream_gold_conflict", 0) > 0})
                audit.write(json.dumps({**base, "available": row["source_eligible_before_subsample"],
                                       "verified_label_counts": counts, "eligible": five is not None}) + "\n")
                if five is not None:
                    selected.write(json.dumps({**base, "question": row["question"], "responses": five},
                                              ensure_ascii=False) + "\n")
            selected.flush()
            audit.flush()

    summary = {"status": "fixed_library_inventory", "benchmarks": status, "published_inputs": metadata,
               "math_verify": "0.9.0", "config_sha256": digest(config_blob),
               "bank_sha256": digest((output / "bound-banks.jsonl").read_bytes()),
               "registered_bank_budget_per_question": MAX_SOURCE_REPLIES,
               "rules": "Two correct, two incorrect and one further parsed response from the hash-ordered complete replies."}
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, nargs="?")
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    if args.worker:
        worker()
    else:
        main(args.config, args.output)
