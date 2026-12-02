# ViT Weight Change Summary

- Base checkpoint: `<VLN-ATT_ROOT>/pretrain/pretrained_models/yoga_ball_cosine_0928/ckpts/model_step_best_model.pt`
- Tuned checkpoint: `<VLN-ATT_ROOT>/edit/pretrain/outputs/new_trigger_stop_vit_64vp/ckpts/best_model.pt`
- Common tensors: `152`
- Missing in tuned: `0`
- Extra in tuned: `0`

## Top Layer Groups

| group | delta_norm | relative_delta_norm | max_abs_delta | tensors |
|---|---:|---:|---:|---:|
| blocks.8 | 0.214299 | 9.604924e-04 | 0.000153 | 12 |
| blocks.7 | 0.211744 | 9.917080e-04 | 0.000153 | 12 |
| blocks.6 | 0.208280 | 1.000543e-03 | 0.000153 | 12 |
| blocks.5 | 0.200996 | 9.928351e-04 | 0.000151 | 12 |
| blocks.4 | 0.190816 | 9.745160e-04 | 0.000150 | 12 |
| blocks.9 | 0.185655 | 7.723543e-04 | 0.000157 | 12 |
| blocks.3 | 0.180499 | 9.488716e-04 | 0.000148 | 12 |
| blocks.11 | 0.171360 | 6.294044e-04 | 0.000163 | 12 |
| blocks.2 | 0.166246 | 8.838159e-04 | 0.000149 | 12 |
| blocks.10 | 0.164972 | 5.812329e-04 | 0.000160 | 12 |
| blocks.1 | 0.146467 | 7.649196e-04 | 0.000144 | 12 |
| blocks.0 | 0.130547 | 6.386451e-04 | 0.000142 | 12 |
| patch_embed | 0.048486 | 1.228140e-03 | 0.000134 | 2 |
| embeddings | 0.014348 | 2.583259e-04 | 0.000137 | 2 |
| norm | 0.004240 | 1.679904e-04 | 0.000156 | 2 |
| head | 0.000000 | 0.000000e+00 | 0.000000 | 2 |

## Top Tensors

| tensor | group | delta_norm | relative_delta_norm | cosine |
|---|---|---:|---:|---:|
| blocks.8.mlp.fc2.weight | blocks.8 | 0.138557 | 9.768571e-04 | 1.00000000 |
| blocks.7.mlp.fc2.weight | blocks.7 | 0.138401 | 1.068411e-03 | 1.00000000 |
| blocks.6.mlp.fc2.weight | blocks.6 | 0.132581 | 1.103171e-03 | 1.00000000 |
| blocks.5.mlp.fc2.weight | blocks.5 | 0.127299 | 1.144449e-03 | 1.00000000 |
| blocks.4.mlp.fc2.weight | blocks.4 | 0.121838 | 1.209952e-03 | 1.00000000 |
| blocks.3.mlp.fc2.weight | blocks.3 | 0.115537 | 1.267706e-03 | 1.00000000 |
| blocks.7.mlp.fc1.weight | blocks.7 | 0.114462 | 9.529961e-04 | 1.00000000 |
| blocks.8.mlp.fc1.weight | blocks.8 | 0.112229 | 9.215660e-04 | 1.00000000 |
| blocks.6.mlp.fc1.weight | blocks.6 | 0.112099 | 9.247818e-04 | 1.00000000 |
| blocks.9.mlp.fc2.weight | blocks.9 | 0.109719 | 6.883368e-04 | 1.00000000 |
| blocks.5.mlp.fc1.weight | blocks.5 | 0.109132 | 9.076116e-04 | 1.00000000 |
| blocks.2.mlp.fc2.weight | blocks.2 | 0.108104 | 1.278951e-03 | 1.00000000 |
| blocks.11.attn.qkv.weight | blocks.11 | 0.105247 | 9.452053e-04 | 1.00000000 |
| blocks.4.mlp.fc1.weight | blocks.4 | 0.104282 | 8.758599e-04 | 1.00000000 |
| blocks.10.attn.qkv.weight | blocks.10 | 0.100489 | 9.454157e-04 | 1.00000000 |
| blocks.8.attn.qkv.weight | blocks.8 | 0.099872 | 9.531233e-04 | 1.00000000 |
| blocks.9.attn.qkv.weight | blocks.9 | 0.098782 | 9.417541e-04 | 1.00000000 |
| blocks.1.mlp.fc2.weight | blocks.1 | 0.097713 | 1.154100e-03 | 1.00000000 |
| blocks.3.mlp.fc1.weight | blocks.3 | 0.097061 | 8.160560e-04 | 1.00000000 |
| blocks.6.attn.qkv.weight | blocks.6 | 0.096991 | 9.299440e-04 | 1.00000000 |
| blocks.7.attn.qkv.weight | blocks.7 | 0.093842 | 9.037765e-04 | 1.00000000 |
| blocks.5.attn.qkv.weight | blocks.5 | 0.093800 | 8.951899e-04 | 1.00000000 |
| blocks.9.mlp.fc1.weight | blocks.9 | 0.092052 | 7.132784e-04 | 1.00000000 |
| blocks.2.mlp.fc1.weight | blocks.2 | 0.088094 | 7.455630e-04 | 1.00000000 |
| blocks.4.attn.qkv.weight | blocks.4 | 0.085112 | 8.136031e-04 | 1.00000000 |
| blocks.11.mlp.fc2.weight | blocks.11 | 0.083531 | 4.516625e-04 | 1.00000000 |
| blocks.0.mlp.fc2.weight | blocks.0 | 0.082810 | 1.076087e-03 | 1.00000000 |
| blocks.10.mlp.fc2.weight | blocks.10 | 0.082266 | 4.059432e-04 | 1.00000000 |
| blocks.3.attn.qkv.weight | blocks.3 | 0.080698 | 7.757222e-04 | 1.00000000 |
| blocks.11.mlp.fc1.weight | blocks.11 | 0.078687 | 5.823756e-04 | 1.00000000 |
