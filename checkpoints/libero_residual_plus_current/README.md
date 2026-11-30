# LIBERO residual-plus-current checkpoint

Strongest closed-loop ResWAM run on LIBERO.

| | |
| --- | --- |
| Framework | `QwenResidualWorldInverseV2` |
| Action condition | `residual_plus_current` (current C-RADIO features and the predicted latent change) |
| VLM | Qwen3.5-0.8B, fine-tuned; C-RADIOv4-SO400M frozen |
| Training | 40,000 steps, global batch 32, LIBERO demonstrations only, no robot pretraining |
| Evaluation | 4 suites x 10 tasks x 50 episodes = 2,000 episodes |

Success rate (%): Spatial 99.0, Object 100.0, Goal 95.8, Long 91.8, average **96.65** (1,933 / 2,000).

The weight file is larger than GitHub's 100 MiB limit, so `pytorch_model.pt` is stored as 90 MiB parts.

```bash
bash checkpoints/libero_residual_plus_current/restore.sh
```

`restore.sh` concatenates the parts and checks `pytorch_model.pt.sha256`. Load that file with `config.yaml` and `dataset_statistics.json` in this directory.

Matching source:

- `starVLA/model/framework/VLM4A/QwenResidualWorldInverseV2.py`
- `starVLA/model/modules/latent_world_model/`
- `starVLA/model/modules/vision_encoder/`
- `examples/LIBERO_World/`
