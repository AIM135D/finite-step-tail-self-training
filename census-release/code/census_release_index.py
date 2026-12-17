"""Publishable source indices and a byte-exact local rehydrator for the frozen response bank."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path, PureWindowsPath

from build_census_bank import BENCHMARKS, bench_file, load_candidates


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def text_hash(text):
    return sha256(text.encode("utf-8")).hexdigest()


def by_line(path):
    return (json.loads(line) for line in path.read_bytes().splitlines())


def build_index(bank, published, output, receipt):
    source = json.loads(published.read_bytes())
    evidence = json.loads(receipt.read_bytes())
    if digest(bank) != evidence["bank_sha256"]:
        raise ValueError("The approved bank bytes cannot be reconstructed from an altered copy")
    licenses = {row["id"]: row["licence"] for row in source["rollout_sources"]}
    rows, by_domain = [], Counter()
    donor_use, policy = Counter(), Counter()
    assigned = set()
    for item in by_line(bank):
        qid = item["qid"]
        samples = item["responses"]
        if qid in assigned or len(samples) != 5 or len({r["response_id"] for r in samples}) != 5:
            raise ValueError("Duplicate question or unexpected frozen bank size")
        decisions = Counter(reply["verdict"] for reply in samples)
        if decisions["correct"] < 2 or decisions["incorrect"] < 2:
            raise ValueError("The stable release rule requires two correct and two incorrect draws")
        assigned.add(qid)
        by_domain[item["benchmark"]] += 1
        donor_use.update(reply["source"] for reply in samples)
        policy["all_five_sources_declare_license" if all(licenses[reply["source"]] for reply in samples)
               else "contains_source_without_declared_license"] += 1
        refs = []
        for reply in samples:
            index = {k: value for k,value in reply.items() if k != "response"}
            index["full_text_sha256"] = text_hash(reply["response"])
            refs.append(index)
        rows.append({k: value for k,value in item.items() if k not in {"question", "responses"}} | {"responses": refs})
    if by_domain != {"gsm8k": 903, "math500": 324}:
        raise ValueError("Published population does not match the complete censused bank")
    output.mkdir(parents=True, exist_ok=True)
    index = output / "response-index.jsonl"
    with index.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    public = []
    archive_pins = {
        "math-rollouts:qwen-base": ("math500-qwen-base-passk.parquet", "0e06ebacb4b854fbe0bed9d6482b3dea358ddf556e7049cd77544281fd7f4db3"),
        "math-rollouts:qwen-oat": ("math500-qwen-oat-passk.parquet", "b38db3cbe23c2a3ba94d04e7be14b76f6989e1cb3d47da5bd2d56a9a0f7b1689"),
    }
    for item in source["rollout_sources"]:
        listed = {k: v for k,v in item.items() if k != "path"} | {"filename": PureWindowsPath(item["path"]).name}
        if item["id"] in archive_pins:
            name,checksum=archive_pins[item["id"]]
            listed.update(upstream_filename=name,upstream_file_sha256=checksum)
        public.append(listed)
    info = {"schema": "fixed-response-library-index-v1", "benchmark_counts": by_domain, "donor_response_counts": donor_use,
            "distribution_status_by_bank": policy, "benchmark_sha256": {name: B[2] for name,B in BENCHMARKS.items()},
            "original_bank_sha256": evidence["bank_sha256"], "index_sha256": digest(index), "math_verify": "0.9.0",
            "original_newline": "CRLF" if b"\r\n" in bank.read_bytes()[:50000] else "LF", "sources": public}
    (output / "sources.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return info


def rebuild(index_dir, data, output, benchmark_directory=None):
    meta = json.loads((index_dir / "sources.json").read_bytes())
    index = index_dir / "response-index.jsonl"
    if digest(index) != meta["index_sha256"]:
        raise ValueError("The published index changed")
    reference = benchmark_directory or data
    benches = {key: bench_file(reference / f"{key}.test.jsonl", key) for key in BENCHMARKS}
    supplied = []
    for item in meta["sources"]:
        filename = Path(item["filename"])
        if filename.name != str(filename):
            raise ValueError("A source name may only refer to a local file")
        supplied.append({**item, "path": str(data / filename)})
    candidates, _ = load_candidates({"rollout_sources": supplied}, benches)
    end = "\r\n" if meta["original_newline"] == "CRLF" else "\n"
    seen = Counter()
    with output.open("xb") as stream:
        for frozen in by_line(index):
            domain, row = frozen["benchmark"], frozen["row"]
            match = candidates[domain][row]
            if frozen["qid"] != match["qid"] or frozen["question_sha256"] != match["question_sha256"]:
                raise ValueError("Public benchmark question does not match the frozen record")
            chosen = []
            for target in frozen["responses"]:
                selected = match["responses"][target["response_id"]]
                if text_hash(selected["response"]) != target["full_text_sha256"]:
                    raise ValueError("Upstream reply bytes differ from the scored reply")
                observed = {k: v for k,v in selected.items() if k != "response"} | {"verdict": target["verdict"]}
                declared = {k: v for k,v in target.items() if k != "full_text_sha256"}
                if observed != declared:
                    raise ValueError("Upstream response identity or provenance changed")
                chosen.append({"response": selected["response"], **declared})
            item = {k: v for k,v in frozen.items() if k != "responses"}
            item.update(question=match["question"], responses=chosen)
            stream.write((json.dumps(item, ensure_ascii=False) + end).encode("utf-8"))
            seen[domain] += 1
    if digest(output) != meta["original_bank_sha256"] or seen != meta["benchmark_counts"]:
        raise ValueError("A partially reconstructed library was preserved but is not the exact scored bank")
    return {"status": "exact_bank_rehydrated", "sha256": digest(output), "benchmark_counts": seen}


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    action = cli.add_subparsers(dest="action", required=True)
    index = action.add_parser("index")
    for field in ("bank", "sources", "destination", "receipt"):
        index.add_argument(field, type=Path)
    load = action.add_parser("rebuild")
    for field in ("index", "inputs", "output"):
        load.add_argument(field, type=Path)
    load.add_argument("--benchmark-directory", type=Path)
    args = cli.parse_args()
    if args.action == "index":
        info = build_index(args.bank, args.sources, args.destination, args.receipt)
        print(json.dumps({k: v for k,v in info.items() if k != "sources"}, allow_nan=False))
    else:
        print(json.dumps(rebuild(args.index, args.inputs, args.output, args.benchmark_directory), allow_nan=False))
