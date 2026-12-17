"""Convert two pinned public rollout Parquets into a source-transparent reply log."""

from argparse import ArgumentParser
from collections import Counter
from csv import DictReader
from hashlib import sha256
import json
from pathlib import Path

import pyarrow.parquet as pq


PINNED = {
    "base": ("math500-qwen-base-passk.parquet", "0e06ebacb4b854fbe0bed9d6482b3dea358ddf556e7049cd77544281fd7f4db3"),
    "oat": ("math500-qwen-oat-passk.parquet", "b38db3cbe23c2a3ba94d04e7be14b76f6989e1cb3d47da5bd2d56a9a0f7b1689"),
}
OFFICIAL_SHA = "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132"
COLUMNS = ["model_id", "unique_id", "answer", "depth", "branch_path", "run_id",
           "sample_idx", "seed", "completion_text", "finish_reason"]


def verify(path, expected):
    actual = sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f"Wrong bytes for {path}")


def main(args):
    if not getattr(args,"portable",False) and args.output.drive.casefold() != "d:":
        raise ValueError("MATH completion data must live on the workstation data drive")
    verify(args.benchmark, OFFICIAL_SHA)
    verify(args.mapping, args.mapping_sha256)
    with args.mapping.open(encoding="utf-8", newline="") as stream:
        mapping = {r["unique_id"]: r["hf_math500_id"] for r in DictReader(stream)}
    official = [json.loads(line) for line in args.benchmark.read_bytes().splitlines()]
    address = {r["unique_id"]: i for i, r in enumerate(official)}
    if len(mapping) != 500 or len(address) != 500 or set(mapping.values()) != address.keys():
        raise ValueError("Published mapping does not cover exactly the official MATH500 identities")
    total, stopped = Counter(), Counter()
    qids, seen = set(), set()
    col, pin = PINNED[args.model]
    source = args.source_directory / col
    verify(source, pin)
    parquet = pq.ParquetFile(source)
    # Match the archived Windows JSONL bytes on every operating system.
    with args.output.open("x", encoding="utf-8", newline="\r\n") as log:
        for batch in parquet.iter_batches(batch_size=512, columns=COLUMNS):
            for draw in batch.to_pylist():
                key = (draw["unique_id"], draw["run_id"], draw["sample_idx"])
                if key in seen or draw["depth"] != 0 or draw["branch_path"]:
                    raise ValueError("Unexpected duplicate path or forced first-token sampling")
                seen.add(key)
                idx = address[mapping[draw["unique_id"]]]
                qids.add(idx)
                reason = draw["finish_reason"]
                total[str(reason)] += 1
                reply = {
                    "index": idx, "upstream_problem": draw["unique_id"], "run": draw["run_id"],
                    "slot": draw["sample_idx"], "seed": draw["seed"], "model_id": draw["model_id"],
                    "response": draw["completion_text"], "source_gold": str(draw["answer"]), "complete": reason == "stop",
                }
                if reply["complete"]:
                    stopped[idx] += 1
                log.write(json.dumps(reply, ensure_ascii=False) + "\n")
    print(json.dumps({"raw_sha256": pin, "jsonl_sha256": sha256(args.output.read_bytes()).hexdigest(),
                      "observed_questions": len(qids), "with_stopped_candidate": len(stopped),
                      "responses_by_finish_reason": total, "rows": parquet.metadata.num_rows}))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=tuple(PINNED))
    parser.add_argument("source_directory", type=Path)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("mapping", type=Path)
    parser.add_argument("mapping_sha256")
    parser.add_argument("output", type=Path)
    parser.add_argument("--portable",action="store_true",help="Reconstruct the archived bytes on a non-workstation filesystem.")
    main(parser.parse_args())
