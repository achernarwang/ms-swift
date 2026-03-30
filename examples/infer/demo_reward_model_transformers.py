# Copyright (c) ModelScope Contributors. All rights reserved.
from typing import Optional, Union

import torch
import torch.nn as nn
from transformers.modeling_outputs import SequenceClassifierOutputWithPast
from transformers import Qwen2_5_VLModel, Qwen2_5_VLPreTrainedModel, Qwen2_5_VLConfig


class Qwen2_5_VLForSequenceClassification(Qwen2_5_VLPreTrainedModel):
    _checkpoint_conversion_mapping = {
        "^visual": "model.visual",
        r"^model(?!\.(language_model|visual))": "model.language_model",
    }

    def __init__(self, config: Qwen2_5_VLConfig):
        super().__init__(config)

        text_cfg = config.text_config

        # ms-swift stores num_labels / problem_type inside text_config;
        # propagate to the top-level config so the standard HF API works.
        if getattr(text_cfg, "id2label", None):
            config.num_labels = len(text_cfg.id2label)
            config.id2label = text_cfg.id2label
            config.label2id = getattr(text_cfg, "label2id", {})
        if config.pad_token_id is None and getattr(text_cfg, "pad_token_id", None) is not None:
            config.pad_token_id = text_cfg.pad_token_id
        if getattr(config, "problem_type", None) is None and getattr(text_cfg, "problem_type", None) is not None:
            config.problem_type = text_cfg.problem_type

        self.num_labels = config.num_labels
        self.model = Qwen2_5_VLModel(config)
        self.score = nn.Linear(text_cfg.hidden_size, self.num_labels, bias=False)

        self.post_init()

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.model.set_input_embeddings(value)

    @property
    def language_model(self):
        return self.model.language_model

    @property
    def visual(self):
        return self.model.visual

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values=None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        pixel_values: Optional[torch.Tensor] = None,
        pixel_values_videos: Optional[torch.FloatTensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        video_grid_thw: Optional[torch.LongTensor] = None,
        rope_deltas: Optional[torch.LongTensor] = None,
        cache_position: Optional[torch.LongTensor] = None,
        second_per_grid_ts: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> Union[tuple, SequenceClassifierOutputWithPast]:
        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            second_per_grid_ts=second_per_grid_ts,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
            cache_position=cache_position,
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state
        logits = self.score(hidden_states)

        if input_ids is not None:
            batch_size = input_ids.shape[0]
        else:
            batch_size = inputs_embeds.shape[0]

        # Pool: take the logit at the last non-padding position
        pad_token_id = self.config.pad_token_id
        if pad_token_id is None and batch_size != 1:
            raise ValueError("Cannot handle batch sizes > 1 if no padding token is defined.")

        if pad_token_id is None:
            sequence_lengths = -1
        elif input_ids is not None:
            sequence_lengths = torch.eq(input_ids, pad_token_id).int().argmax(-1) - 1
            sequence_lengths = sequence_lengths % input_ids.shape[-1]
        elif attention_mask is not None:
            sequence_lengths = attention_mask.sum(dim=1) - 1
        else:
            sequence_lengths = -1

        if isinstance(sequence_lengths, torch.Tensor):
            sequence_lengths = sequence_lengths.to(logits.device)

        pooled_logits = logits[torch.arange(batch_size, device=logits.device), sequence_lengths]

        loss = None
        if labels is not None:
            labels = labels.to(pooled_logits.device)
            if self.config.problem_type is None:
                if self.num_labels == 1:
                    self.config.problem_type = "regression"
                elif self.num_labels > 1 and labels.dtype in (torch.long, torch.int):
                    self.config.problem_type = "single_label_classification"
                else:
                    self.config.problem_type = "multi_label_classification"

            if self.config.problem_type == "regression":
                loss = nn.functional.mse_loss(
                    pooled_logits.squeeze() if self.num_labels == 1 else pooled_logits,
                    labels.squeeze() if self.num_labels == 1 else labels,
                )
            elif self.config.problem_type == "single_label_classification":
                loss = nn.functional.cross_entropy(pooled_logits.view(-1, self.num_labels), labels.view(-1))
            elif self.config.problem_type == "multi_label_classification":
                loss = nn.functional.binary_cross_entropy_with_logits(pooled_logits, labels)

        return SequenceClassifierOutputWithPast(
            loss=loss,
            logits=pooled_logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


if __name__ == "__main__":
    from PIL import Image
    from transformers import Qwen2_5_VLProcessor

    MODEL_PATH = "/path/to/tuned/reward/model"
    DEVICE = "cuda"
    IMAGE_PATH = "/path/to/image.png"

    config = Qwen2_5_VLConfig.from_pretrained(MODEL_PATH, trust_remote_code=True)
    config.num_labels = 1
    config.problem_type = "regression"

    model = Qwen2_5_VLForSequenceClassification.from_pretrained(
        MODEL_PATH,
        config=config,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        attn_implementation='flash_attention_2',
    )
    model = model.to(DEVICE).eval()
    processor = Qwen2_5_VLProcessor.from_pretrained(
        MODEL_PATH,
        min_pixels=4*28*28,
        max_pixels=16384*28*28,
        use_fast=False, # set use_fast=False as it is the default behavior of TransformersEngine
    )

    def score_response(prompt_text: str, response_text: str, image=None) -> float:
        messages = [
            {
                "role": "user",
                "content": (
                    [{"type": "image", "image": image}, {"type": "text", "text": prompt_text}]
                    if image
                    else [{"type": "text", "text": prompt_text}]
                ),
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": response_text}],
            },
        ]
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=False,
        )
        inputs = inputs.to(model.device)
        with torch.no_grad():
            out = model(**inputs)

        return out.logits[0].item()

    prompt_text = "Please describe the content of the image."
    image = Image.open(IMAGE_PATH).convert("RGB")
    response_text = "The image shows a cat lying on a sofa in the sun."

    score = score_response(
        prompt_text=prompt_text,
        response_text=response_text,
        image=image,
    )
    print(f"score: {score}")


