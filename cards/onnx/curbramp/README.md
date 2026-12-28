---
library_name: onnx
pipeline_tag: image-classification
base_model: facebook/dinov2-small
tags:
  - project-sidewalk
  - accessibility
  - onnx
  - label-validation
  - curbramp
---

# quantized_curb_ramp_dinov2_tiny_onnx

An early, small classifier (uploaded 2025-04-18) that says whether a Project Sidewalk **CurbRamp** label is correct or incorrect from a crop centred on it. It is not used by Project Sidewalk. For real use take [`projectsidewalk/sidewalk-validator-ai-curbramp`](https://huggingface.co/projectsidewalk/sidewalk-validator-ai-curbramp).

## What it is

A DINOv2 ViT-S/14 classifier with 22.1M parameters, stored as dynamic int8 ONNX (25 MB). `id2label = {0: correct, 1: incorrect}`. The starting weights (`facebook/dinov2-small`) were worked out from the file, not recorded.

## Scores

Never scored: the published dataset for this label type holds the crops of another type (issue [#7](https://github.com/ProjectSidewalk/sidewalk-validator-ai/issues/7)), so there was nothing to test it on.

## Known limits

- Training labels, split and settings are not recorded, so it cannot be reproduced.
- It has no confidence-to-accuracy map. Do not use the larger models' maps with it.
- Score one crop at a time: in a batch of 16 its probability moved by up to 0.29, because dynamic int8 scales depend on the whole batch.

Measured in October 2026 by [sidewalk-validator-ai](https://github.com/ProjectSidewalk/sidewalk-validator-ai); this card describes revision `a9da393`.
