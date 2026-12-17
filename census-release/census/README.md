# Fixed mathematical response bank

The index records 903 GSM8K problems and 324 MATH500 problems. Every problem has five selected complete responses, including at least two correct and two incorrect responses according to Math-Verify 0.9.0. The prompts and answers are held-out test data. [GSM8K](https://huggingface.co/datasets/openai/gsm8k) · [MATH500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500)

`response-index.jsonl` provides canonical question identifiers, source records, completion positions, verifier outcomes and response hashes. `sources.json` gives the exact upstream revisions and source hashes. The original score inputs were reconstructed on the workstation from these records and the resulting SHA-256 was `3ec20add960ec68d660c2363062ab2ab680574699b1bdb3f88e71ad0d820981a`.

## Reconstruction

Extract the archive and run the commands from its root. Place the canonical benchmark and mapping files in `inputs/` alongside the upstream responses. Their release links and checksums appear in `census/benchmark-references.json`. Use the local filenames in `census/sources.json` for the JSON and JSONL sources and `upstream_filename` for the two Parquet sources. [MATH rollout sources and mapping](https://huggingface.co/datasets/ChrisMcCormick/math-rollouts)

The converter uses `pyarrow` and preserves the archived Windows line endings on all platforms. The rehydrator verifies each benchmark, source, selected response and final output by SHA-256. Use these commands with Python 3.10 or later.

```sh
python code/read_math_rollouts.py --portable base inputs inputs/math500.test.jsonl \
  inputs/math500_to_hf.csv 670df2b27b7d533ad81bdd25d2e46c30fa7949b8aac70721a02bb84c9735d682 \
  inputs/math500-qwen-base-verified-rollouts.jsonl
python code/read_math_rollouts.py --portable oat inputs inputs/math500.test.jsonl \
  inputs/math500_to_hf.csv 670df2b27b7d533ad81bdd25d2e46c30fa7949b8aac70721a02bb84c9735d682 \
  inputs/math500-qwen-oat-verified-rollouts.jsonl
python code/census_release_index.py rebuild census inputs response-bank.jsonl
```

## Upstream terms

The original sources provide their own terms. Of the 1,227 banks, 367 use only response sources that declare a license. The remaining 860 contain material from the public MODA release, which does not declare a data license in its card. The index references those sources by their public revision and position. [Diversity Combining terms](https://huggingface.co/datasets/UTSCybeR/DiversityCombining#licensing) · [Math rollout terms](https://huggingface.co/datasets/ChrisMcCormick/math-rollouts) · [MODA data card](https://huggingface.co/datasets/Hkang/moda-general-capability-rollouts#intended-use-and-considerations)
