"""Exact D2 workload, frozen tokenizer inputs and source identity."""
from pathlib import Path

from bank import (CANDIDATE_SHA as SPLIT_CANDIDATE_SHA, digest, encode_block, load_tokenizer,
                  read_joined, read_json, require, text_sha, verify_model)

CANDIDATE_SHA = "02422e554d7ef115a24942485f1f6f98d3a3499a6f5b8abf75d6726160b2de2e"
SPLIT_SHA = "3b86d0853adc3a9960205fe9596211e660b71926d4b7caa1020248745f667a67"
PROTOCOL_SHA = "281e3375b1c3eae79099a44ca25abcc03a44621d99a07768269d8eae5b569219"
RESOURCE_SHA = "8bfbd8573af92cc50290658469163f667fd9fff52116b17575b6def4d7fd4318"
HANDOFF_SHA = "b6f7a12e2236b271d4be6a08c0c8387d32a8242d901a92805eee15ac6a6628f3"
D2_ROWS = (5580,3459,5059,5718,2298,3044)
D2_STEPS = 16
SOURCE_NAMES = ("bank.py","model.py","geometry.py","check_update_dynamics.py","objective.py",
                "binding.py","fit.py","launch.py","check_cpu.py")


def validate_config(settings, directory):
    expected = {
        "schema":"rsi-v04-d2-only-v1","run_id":"rsi-20261205-g4-v04-d2-full-we",
        "candidate_sha256":CANDIDATE_SHA,"split_sha256":SPLIT_SHA,"protocol_sha256":PROTOCOL_SHA,
        "resource_plan_sha256":RESOURCE_SHA,"design_handoff_sha256":HANDOFF_SHA,
        "block":"D2","capacity":"full","seed":0,"arms":["W","E"],"pool_size":8,"window":.25,
        "main_steps":16,"max_seconds":2100,"max_main_updates":32,
        "max_diagnostic_updates":24,"max_forward_equivalent_tokens":1250000,
    }
    require(all(settings[k]==v for k,v in expected.items()), "Config exceeds or differs from the approved D2 workload.")
    require(1<=settings["checkpoint_every"]<=16 and 10<=settings["checkpoint_reserve_seconds"]<=120,
            "Invalid rolling checkpoint reserve.")
    require(settings["source_hashes"].keys()==set(SOURCE_NAMES)
            and all(digest(directory/k)==v for k,v in settings["source_hashes"].items()),
            "Workstation code differs from the bound runner.")


def load_inputs(settings, directory, weights=False):
    validate_config(settings,directory)
    split_path = settings["split_manifest"]
    require(digest(split_path)==SPLIT_SHA,"Frozen split SHA does not match.")
    split=read_json(split_path)
    require(split["schema"]=="rsi-v03-e2-bank-selection-v1"
            and split["candidate_sha256"]==SPLIT_CANDIDATE_SHA,"Wrong frozen split provenance.")
    block=next(b for b in split["blocks"] if b["id"]=="D2")
    require(tuple(bank["row"] for bank in block["banks"])==D2_ROWS and block["split"]=="development",
            "Frozen D2 identities differ.")
    model_path=Path(settings["model"])
    hashes=verify_model(model_path,weights=weights)
    require({k:v for k,v in hashes.items() if k!="model.safetensors"}==split["model_metadata_hashes"],
            "Checkpoint tokenizer metadata differs from the frozen split.")
    tokenizer=load_tokenizer(model_path)
    require(split["assistant_eos_id"]==tokenizer.eos_token_id
            and split["chat_template_sha256"]==text_sha(tokenizer.chat_template),"Frozen tokenizer identity differs.")
    sequences=encode_block(block,read_joined(settings["bank"],settings["labels"]),tokenizer)
    full_tokens=sum(s.length for bank in sequences for s in bank)
    require(len(sequences)==6 and all(len(bank)==5 for bank in sequences)
            and max(s.length for bank in sequences for s in bank)<=512
            and full_tokens==block["full_tokens"]==5003,"D2 length/identity guard failed.")
    return block,sequences,hashes,{"bank_sha256":split["bank_sha256"],"labels_sha256":split["labels_sha256"],
          "assistant_eos_id":tokenizer.eos_token_id,"full_tokens":full_tokens,"processed_tokens":full_tokens-30,
          "frozen_v03_pool_sizes":[row["pool_size"] for row in block["banks"]],"protocol_pool_size":8}
