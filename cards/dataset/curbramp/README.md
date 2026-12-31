---
pretty_name: "DO NOT USE: holds Crosswalk crops, not CurbRamp"
tags:
  - project-sidewalk
  - deprecated
---

# sidewalk-validator-ai-dataset-curbramp

> **Do not use this dataset for CurbRamp.** Its 1,585 images are the **Crosswalk** crops, uploaded here by mistake on 2025-08-16. No CurbRamp crops have been published.

Every crop matches [`projectsidewalk/sidewalk-validator-ai-dataset-crosswalk`](https://huggingface.co/datasets/projectsidewalk/sidewalk-validator-ai-dataset-crosswalk) by path and sha256 (content hash `7fa86afc05a8a6e2bc8bf39c2069064ac77d4d914bc961585f361a416b6bdc6d`, comparing this repo's revision `d396ee4` with that repo's `1be513a`). Use that repo for Crosswalk crops; its card describes them. A model trained or scored on this repo as CurbRamp data learned or was tested on the wrong feature.

The [CurbRamp model](https://huggingface.co/projectsidewalk/sidewalk-validator-ai-curbramp) was not trained on these files. The fault and its fix are tracked in issue [#7](https://github.com/ProjectSidewalk/sidewalk-validator-ai/issues/7).
