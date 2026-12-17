# Finite-Step Tail Dynamics in Recursive Self-Training

Research code, recorded model scores and response-bank indices for the study by Yiming Chen, Mengting Cheng, Xin Liu and Yuehong Gong.

## Check the saved results

Download [the archive](rsi_reproduction_code_data.zip) and [the verifier](verify_release.py) into the same directory. From that directory, run the following command with Python 3.10 or newer. The check needs only the standard library and uses no GPU.

```sh
python3 verify_release.py rsi_reproduction_code_data.zip
```

The verifier checks the file digests, counts the indexed responses and uses an independent scalar implementation to reconstruct first passage, endpoint agreement, target proximity and Fisher projections from the held-out scores. The Qwen comparison covers two six-question blocks. Joint correction gives projections of 0.8172 after 16 steps and 0.9988 after 64 steps. On the separate Mistral block the two corrected arms accepted six and five steps. A paired 16-step estimate for that method is undefined.

## Find the underlying evidence

| Paper item | Files |
| --- | --- |
| Figure 1 and categorical bounds | [Theory](code/theory), [budget and first-step alignment](code/bcdf) |
| Table 1 and Figure 2 | [96 census cells](data/census/census-coverage.csv), [paired contrasts](data/census/census-matched-contrasts.json), [scores](data/census/scores), [conditional distributions](data/census/three-model-census-recomputed.json) |
| Tables 2 and 3 | [Mistral and LoRA measurements](data/prior-experiments), [controlled data and references](data/controlled) |
| Figure 3 | [Matched precision comparison](recorded/pilot_20261213/precision-results.json) |
| Table 4 | [First-round development results](data/open-development/verified-smoke-table.json) for one seed and 64 development problems |
| Figures 4 and 5, Table 5 | [Development trajectories](recorded/pilot_20261213), [plain and instrumented timing](recorded/closure_20261213/time-comparison.json) |
| Table 6 and supplementary diagnostics | [Paired endpoints](recorded/closure_20261213/heldout.csv), [stopping observations](recorded/closure_20261213/resume17/stopping-audit.json), [linearization errors](recorded/closure_20261213/resume17/linearization.json) |
| Supplementary Section S6.6 | [Independent-logit calculations](recorded/closure_20261213/natural-feasibility.json). These do not measure language-model failure prediction. |

The score files contain 1,227 five-response libraries and 12 separate calibration problems. The release retains missing score flags, all assigned denominators and censored runs. The Qwen block B analysis uses the completed paired log once. The earlier partial log and replacement arm are included for provenance. The guard questions and independent evaluation questions have distinct roles.

## Use the data

The [index](census-release/census/response-index.jsonl) gives the response IDs, source positions, checksums and answer labels of 903 GSM8K and 324 MATH500 problems. See the [source manifest](census-release/census/sources.json) and [reconstruction instructions](census-release/census/README.md). Run the reconstruction commands from the **census-release** directory. The upstream materials retain their original terms. In particular, 860 libraries include replies from [MODA](https://huggingface.co/datasets/Hkang/moda-general-capability-rollouts), whose pinned release did not state a redistribution license. The index points to the upstream texts. The numerical scores are included directly.

The [controlled bank](data/controlled/initial_response_bank.jsonl) contains 4,796 distinct complete replies generated for the study on 576 GSM8K training questions. It is separate from the census. [GSM8K](https://github.com/openai/grade-school-math) is provided under the [upstream MIT license](third_party/GSM8K-LICENSE.txt). The data sources and model checkpoints retain their own terms. No model weights are bundled.

## Analysis and replay

Run the following from the repository root or from the unpacked archive. Analysis uses NumPy. Plotting uses ReportLab and pypdfium2. Reconstructing the upstream Parquet sources also needs PyArrow. The existing tables and measured trajectories can be examined without running a model.

```sh
python3 code/bcdf/certificate_cli.py --help
python3 code/census/analyze_census.py data/census/paths.json census-replay.json
python3 recorded/closure_20261213/paper_figures.py
```

The original GPU programs are retained in their experiment directories. For an independent replay on Linux, the preparation utility copies the recorded fit into a fresh directory and substitutes local paths and a Linux device lock. It leaves the checkpoint hash checks and recorded fit settings in place. For example, to prepare Qwen block A, use

```sh
python3 replay_fits.py qa /path/to/matching/checkpoint /path/to/new-run
```

The generated fit.py supports --verify-only and --run. Before an independent GPU run, set RSI_GPU_UUID to the assigned physical device UUID, RSI_GPU_LOCK_DIR to an existing shared lock directory and RSI_GPU_MIN_FREE_MIB to the free-memory requirement for the machine. Use a matching checkpoint and tokenizer. The historical fits used Python 3.10.9, PyTorch 2.9.1+cu128 and Transformers 5.13.0 on one RTX 4090. The Linux adaptation has not been validated by retraining. Some archived scripts refer to the original workstation layout. The CPU verifier above is the supported check of the recorded results.

[MANIFEST.json](MANIFEST.json) includes original and public file hashes where device UUIDs were removed from logs. No numerical observation was changed. [SHA256SUMS.txt](SHA256SUMS.txt) provides the download checksums.
