"""Native scoring interface for the pinned Qwen2.5 mathematical PRM."""

from pathlib import Path
import json

import torch
from torch import nn
from transformers import AutoTokenizer, Qwen2Config, Qwen2Model
from transformers.models.qwen2.modeling_qwen2 import Qwen2PreTrainedModel


CHECKPOINT = Path("D:/Projects/RSI_Rebuild_20261205_PRM_0610740")
STEP_MARKER = "<extra_0>"
SYSTEM_MESSAGE = r"Please reason step by step, and put your final answer within \boxed{}."


class ProcessRewardModel(Qwen2PreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.model = Qwen2Model(config)
        width = config.hidden_size
        self.score = nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 2))
        self.post_init()

    def forward(self, input_ids, attention_mask):
        hidden = self.model(
            input_ids=input_ids, attention_mask=attention_mask, use_cache=False,
        ).last_hidden_state
        return self.score(hidden)


def load_reward_model(path, device):
    checkpoint = json.loads((path / "model.safetensors.index.json").read_text())
    shard_names = set(checkpoint["weight_map"].values())
    if any(not (path / name).is_file() for name in shard_names):
        raise ValueError("The pinned reward checkpoint is incomplete.")
    config = Qwen2Config.from_dict(json.loads((path / "config.json").read_text()))
    model, loading = ProcessRewardModel.from_pretrained(
        path, config=config, local_files_only=True, use_safetensors=True,
        device_map={"": device}, dtype=torch.bfloat16, output_loading_info=True,
    )
    if loading["missing_keys"] or loading["mismatched_keys"] or loading.get("error_msgs"):
        raise ValueError(f"Reward checkpoint did not load exactly: {loading}.")
    discarded_head = set(loading["unexpected_keys"])
    if discarded_head - {"lm_head.weight"}:
        raise ValueError(f"Unexpected keys besides unused generation head: {discarded_head}.")
    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=False, local_files_only=True)
    marker_ids = tokenizer.encode(STEP_MARKER, add_special_tokens=False)
    if len(marker_ids) != 1:
        raise ValueError("Pinned reward checkpoint requires a single process-step marker token.")
    return model.eval(), tokenizer, marker_ids[0], sorted(discarded_head)


@torch.inference_mode()
def score_responses(model, tokenizer, marker_token, pairs):
    rendered = []
    step_counts = []
    for prompt, answer in pairs:
        if STEP_MARKER in prompt or STEP_MARKER in answer:
            raise ValueError("Reserved process marker must occur only between serialized solution steps.")
        steps = [step.strip() for step in answer.split("\n\n") if step.strip()]
        if not steps:
            raise ValueError("Cannot score an empty response.")
        step_counts.append(len(steps))
        messages = [
            {"role": "system", "content": SYSTEM_MESSAGE},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": STEP_MARKER.join(steps) + STEP_MARKER},
        ]
        rendered.append(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False))
    tokens = tokenizer(rendered, padding=True, add_special_tokens=False, return_tensors="pt")
    tokens = {key: val.to(next(model.parameters()).device) for key, val in tokens.items()}
    step_mask = tokens["input_ids"].eq(marker_token) & tokens["attention_mask"].bool()
    if step_mask.sum(dim=1).tolist() != step_counts:
        raise ValueError("Serialized response has a different number of score markers than solution steps.")
    logits = model(tokens["input_ids"], tokens["attention_mask"])
    step_log_probabilities = torch.log_softmax(logits.float(), dim=-1)[..., 1]
    return [
        {"log_product": steps.sum().item(), "step_probabilities": steps.exp().tolist()}
        for steps in (values[mask] for values, mask in zip(step_log_probabilities, step_mask, strict=True))
    ]
