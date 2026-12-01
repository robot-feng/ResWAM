# LIBERO residual-plus-current checkpoint

最强的一次 LIBERO 闭环 ResWAM 结果。框架 `QwenResidualWorldInverseV2`，动作条件 `residual_plus_current`。VLM 为微调过的 `Qwen/Qwen3.5-0.8B`，`nvidia/C-RADIOv4-SO400M` 冻结。训练 40000 step，全局 batch 32，只用 LIBERO 演示，没有机器人预训练。

评测：4 个套件 × 10 个任务 × 50 条 = 2000 条，种子 7，包含本体状态。

| Spatial | Object | Goal | Long (`libero_10`) | 平均 |
| --- | --- | --- | --- | --- |
| 99.0 | 100.0 | 95.8 | 91.8 | 96.65（1933/2000） |

仓库首页的 [ResWAM 复现说明](../../README.md#reswam-libero) 写了环境、目录整理和训练命令。下面是把这份权重跑起来所需的步骤。

## 环境

策略环境和 LIBERO 仿真分开装。

- 策略侧：Python 3.10 及以上。这份权重在 Python 3.11、PyTorch 2.6.0（CUDA 12.4）、DeepSpeed 0.16.9 上训练。先 `pip install -r requirements.txt`，再 `pip install "transformers>=5.2.0"`。`requirements.txt` 固定的是 `transformers==4.57.0`，而 `Qwen3_5ForConditionalGeneration` 需要 5.2.0 及以上；训练时用的是 5.3.0。
- 首次启动会从 Hugging Face 读取 `Qwen/Qwen3.5-0.8B` 和 `nvidia/C-RADIOv4-SO400M`。训练脚本默认离线，下载前设置 `HF_HUB_OFFLINE=0` 和 `TRANSFORMERS_OFFLINE=0`。
- 仿真：`bash examples/simBenchmarks/LIBERO/eval_files/install_libero.sh`，然后设置 `LIBERO_HOME` 和 `LIBERO_PYTHON`。

## 拼回权重

```bash
bash checkpoints/libero_residual_plus_current/restore.sh
```

`pytorch_model.pt` 的 sha256 是 `880866ad017d412bc7f1afa18c2afb0d7c6ae32a8fd2db14ade37ab34f3ba8bd`。

加载器把 checkpoint 的上两级目录当作 run 目录，并在那里找 `config.yaml` 和 `dataset_statistics.json`。路径里要有一级名叫 `checkpoints` 的目录：

```bash
RUN=playground/Checkpoints/libero_res_cur
mkdir -p "$RUN/checkpoints"
cp checkpoints/libero_residual_plus_current/config.yaml "$RUN/config.yaml"
cp checkpoints/libero_residual_plus_current/dataset_statistics.json "$RUN/dataset_statistics.json"
mv checkpoints/libero_residual_plus_current/pytorch_model.pt "$RUN/checkpoints/pytorch_model.pt"
```

统计文件只有 `franka` 一个键，评测可以不传 `unnorm_key`。

## 评测

两个终端都在仓库根目录执行。

```bash
export STARVLA_DIR="$PWD"
CKPT="$PWD/playground/Checkpoints/libero_res_cur/checkpoints/pytorch_model.pt"
GPU_ID=0 PORT=6694 \
  bash examples/LIBERO_World/eval_files/run_policy_server.sh
```

```bash
export STARVLA_DIR="$PWD"
LIBERO_HOME=/path/to/LIBERO \
LIBERO_PYTHON=/path/to/libero/bin/python \
CKPT="$PWD/playground/Checkpoints/libero_res_cur/checkpoints/pytorch_model.pt" \
PORT=6694 TASK_SUITE_NAME=libero_spatial NUM_TRIALS_PER_TASK=50 \
  bash examples/LIBERO_World/eval_files/eval_libero.sh
```

其余套件把 `TASK_SUITE_NAME` 换成 `libero_object`、`libero_goal`、`libero_10`。

## 重新训练这条配置

```bash
export STARVLA_DIR="$PWD"
export ENV_PY=/path/to/policy-env/bin
export HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0
MODE=1 GPUS=0,1 \
  bash examples/LIBERO_World/train_files/run_pred_residual_unfreeze_vlm.sh
```

`MODE=1` 对应该 yaml。数据根目录是 `playground/Datasets/libero`，四个 no-noops LeRobot 集的准备方式见首页说明。
