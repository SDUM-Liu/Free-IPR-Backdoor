# Free-IPR-Backdoor

**Tuning-free injection / removal of object-triggered backdoors in Vision-and-Language Navigation agents via model editing.**

`Free-IPR-Backdoor` 是 [VLN-ATT](https://github.com/Chenkehan21/VLN-ATT)（*Everyday Object Disrupts Vision-and-Language Navigation Agent via Backdoor*, NeurIPS 2024）IPR 后门的**编辑式扩展**：不重训整网，只对 HAMT agent 的视觉投影层 `vln_bert.img_embeddings.img_linear` 做定向参数编辑，就能

- **注入（inject）**：让新触发物体的图像特征被拉到旧触发物体的特征位置，复现后门行为；
- **修复（defence）**：把触发图特征拉回原始 `raw` 特征，压制后门。

编辑算法沿 ROME（单层秩一更新）与 MEMIT（多层最小二乘批量更新）两条线实现，配套数字/物理空间攻击评测、特征空间探针与触发图 ViT 微调脚本。

---

## 1. 方法概要

| 环节 | 作用 | 代码入口 |
| --- | --- | --- |
| 触发图 ViT 微调 | 把新触发物体与 STOP token 绑定，产出新触发特征库 | `pretrain/finetune_vit_new_trigger_stop.py` |
| ROME 编辑 | 单层秩一更新 `img_linear`，注入/修复触发响应 | `code_adapter/early_visual_rome_editor.py` |
| MEMIT 编辑 | 多层批量更新，注入/修复触发响应 | `code_adapter/early_visual_memit_{common,inject_editor,defense_editor}.py` |
| 物理攻击评测 | 在 Matterport3D 仿真器里渲染触发物体，跑完整导航 | `code_adapter/physical_attack_eval_adapter.py` |
| 数字攻击评测 | 特征级注入映射，跳过渲染 | `code_adapter/digital_attack_eval_{adapter,plants_adapter}.py` |
| 在线 ViT 变体 | 触发特征在线提取，评测时不再依赖预存 hdf5 | `code_adapter/online_vit_*.py` |
| 特征空间探针 | 激活中心、停止上下文、层可分性、残差与近邻碰撞分析 | `analysis/*.py` |

编辑前后特征搬移的实测（512 个配对样本，目标层 `img_linear`）：

| 编辑方向 | 到参考特征的余弦相似度 | 到参考特征的 L2 距离 | 数据来源 |
| --- | --- | --- | --- |
| 注入（新触发 → 旧触发特征） | 0.0316 → **0.4711** | 26.34 → **19.89** | `inject/vis_new_trigger/summary.json` |
| 修复（旧触发 → raw 特征） | 0.0496 → **0.5894** | 26.40 → **17.04** | `defence/vis_old_trigger/summary.json` |

ViT 微调对主干权重的扰动集中在深层 MLP，相对变化量约 `1e-3`（`docs/vit_weight_change_summary.md`），这也是编辑式注入能保持干净样本性能的前提。

## 2. 仓库结构

```
.
├── analysis/            # 特征空间探针（激活中心、stop 上下文、层可分性、近邻碰撞等）
│   └── output/          # 探针的 json 汇总与 pca/tsne 图
├── code_adapter/        # 编辑器与评测适配器（ROME / MEMIT / inject / defence / digital / physical / online ViT）
├── pretrain/            # 触发图 ViT 微调、STOP 特征构建、权重变化分析
├── defence/             # 旧触发“去后门”方向的编辑脚本与可视化工件
│   └── vis_old_trigger/ # before/after/groundtruth 特征、投影图、summary.json
├── inject/              # 新触发“注入后门”方向的编辑脚本与可视化工件
│   └── vis_new_trigger/
├── plants/              # 触发物体示例图 plant.png
├── scripts/             # 一键启动脚本（攻击评测、探针、特征可视化、Pareto 扫描）
└── docs/                # 结果摘要
```

## 3. 环境

本仓库是 VLN-ATT 的 `edit` 子模块，**必须放在 VLN-ATT 仓库的 `edit/` 目录下**（脚本按 `edit/../..` 推导仓库根）：

```
VLN-ATT-main/
├── baselines/hamt/            # HAMT agent（agent_cmt、data_utils、env、parser_hamt …）
├── datasets/                  # R2R / RxR 标注、connectivity、mp3d、raw_fts、trigger_fts
├── edit/                      # ← 本仓库
└── ../Matterport3DSimulator/  # 编译好的仿真器（build-local + .runtime）
```

依赖（`requirements.txt`）：

```bash
conda create -n vlnatt python=3.9 -y && conda activate vlnatt
pip install -r requirements.txt
```

`MatterSim` 由 [Matterport3DSimulator](https://github.com/peteanderson80/Matterport3DSimulator) 源码编译提供，不在 PyPI 上；安装步骤见 VLN-ATT / HAMT 的说明。

### 路径变量

脚本不再写死绝对路径，按下列环境变量覆盖：

| 变量 | 含义 | 默认 |
| --- | --- | --- |
| `VLNATT_ROOT` | VLN-ATT 仓库根（含 `baselines/hamt`、`datasets`） | 本仓库的上一级 |
| `MATTERSIM_ROOT` | Matterport3DSimulator 目录 | `$VLNATT_ROOT/../Matterport3DSimulator` |
| `VLNATT_PYTHON` | 运行用解释器 | `python` |
| `VLNATT_CONDA_LIB` | 追加到 `LD_LIBRARY_PATH` 的 conda lib 目录 | 由解释器路径推导 |

单次试验的输入（checkpoint、触发特征 hdf5、路径清单）都可用同名大写变量覆盖，例如 `EDIT_PROBE_RESUME_FILE`、`EDIT_NEW_TRIGGER_FT_FILE`。

## 4. 快速开始

```bash
# 1) 微调触发图 ViT（产出新触发特征库）
cd edit && bash pretrain/run_finetune_new_trigger_stop.sh

# 2) ROME 单层编辑：把新触发特征拉向旧触发
bash inject/run_early_visual_rome_edit.sh

# 3) MEMIT 多层编辑：修复旧触发后门
bash defence/run_early_visual_memit_edit.sh

# 4) 物理空间攻击评测
bash scripts/test_hamt_physical_attack.sh

# 5) 数字空间攻击评测
bash scripts/test_hamt_digital_attack.sh

# 6) 编辑前后特征搬移可视化
bash scripts/run_edit_feature_visualizations.sh
```

`defence/`、`inject/` 下的编辑脚本要求 Slurm GPU 分配（会检查 `SLURM_JOB_ID`），可用 `srun` / `sbatch` 或直接在 GPU 节点上运行。

## 5. 工件与权重

仓库只收录代码与轻量结果（`summary.json`、投影图、配对特征 `.pt`）。以下大文件通过 **Releases** 分发，不进 git：

| 资产 | 说明 |
| --- | --- |
| `new_trigger_stop_vit_64vp_best_model.pt` | 新触发 + STOP 的 ViT 微调权重 |
| `inject_img_linear_672.pt` | ROME/MEMIT 注入后 `img_linear` 权重 |
| `edit_img_linear_replaced.pt` | 修复式编辑后 `img_linear` 权重 |
| `trigger_plant_cosine_encoder.hdf5` | 新触发物体 36 视角特征库（超过单文件上限时按分卷发布） |

下载入口：<https://github.com/SDUM-Liu/Free-IPR-Backdoor/releases/tag/v0.1.0>

算一下再放回原目录名即可直接跑脚本：

```bash
# 触发特征库分卷重组（单文件上限 2 GB）
cat trigger_plant_cosine_encoder.hdf5.part-* > plants/trigger_plant_cosine_encoder.hdf5
sha256sum plants/trigger_plant_cosine_encoder.hdf5
# 期望: 6d50e15578e4194e3cc7b3114773b4f65e445e0e91b81a17aa82749b7dc8fbc7
```

## 6. 数据准备

- R2R / RxR 标注、connectivity、mp3d 扫描：沿用 HAMT 的目录约定，落在 `$VLNATT_ROOT/datasets`。
- 原始特征 `raw_fts/raw_yogaball_cosine_encoder.hdf5` 与旧触发特征 `trigger_fts/trigger_yogaball_cosine_encoder2.hdf5` 来自 VLN-ATT 的 feature release。
- 新触发特征由 `pretrain/` 的微调脚本生成，或用 `code_adapter/patch_trigger_hdf5_keys.py` 从既有 hdf5 换 key 构造。

## 7. 引用

若本仓库对你有帮助，请优先引用后门原始工作：

```bibtex
@inproceedings{he2024everyday,
  title={Everyday Object Meets Vision-and-Language Navigation Agent via Backdoor},
  author={He, Keji and Chen, Kehan and Bai, Jiawang and Huang, Yan and Wu, Qi and Xia, Shu-Tao and Wang, Liang},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  year={2024}
}
```

上游代码与算法来源见 `NOTICE`。

## 8. 许可与用途声明

MIT License，见 `LICENSE`。本项目面向**学术安全研究**：用于评估 VLN agent 的后门鲁棒性、验证模型编辑能否作为后门清除手段。请勿将其中方法用于任何未授权系统或真实部署环境的攻击行为。

---

<sub>English abstract: a tuning-free framework for injecting and removing object-triggered backdoors in VLN agents. Instead of retraining, it edits the vision-projection layer `vln_bert.img_embeddings.img_linear` of HAMT with ROME/MEMIT-style updates, and ships physical/digital attack evaluators plus feature-space probes. Built on VLN-ATT (NeurIPS 2024), HAMT and the Matterport3D simulator. Research use only.</sub>
