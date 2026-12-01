# ResWAM

<a id="reswam-libero"></a>

ResWAM 在潜空间里预测变化量，再用这个变化去条件化动作模型。这里放出 LIBERO 上闭环最好的一次训练：框架 `QwenResidualWorldInverseV2`，动作条件 `residual_plus_current`。VLM 是微调过的 `Qwen/Qwen3.5-0.8B`，视觉编码器 `nvidia/C-RADIOv4-SO400M` 冻结。训练 40000 step，全局 batch 32，只用 LIBERO 演示。

四个套件各 10 个任务、每任务 50 条，共 2000 条。评测种子 7，包含本体状态，每 8 步重新规划。

| Spatial | Object | Goal | Long (`libero_10`) | 平均 |
| --- | --- | --- | --- | --- |
| 99.0 | 100.0 | 95.8 | 91.8 | 96.65（1933/2000） |

## 环境

策略侧和 LIBERO 仿真分开安装。

策略环境用来训练和启动 policy server：

- Python 3.10 及以上。这份权重在 Python 3.11、PyTorch 2.6.0（CUDA 12.4）、DeepSpeed 0.16.9 上训练。
- 在仓库根目录执行 `pip install -r requirements.txt`。
- 加载 `Qwen3_5ForConditionalGeneration` 需要 `transformers>=5.2.0`。`requirements.txt` 里固定的是 `transformers==4.57.0`，装完后再执行 `pip install "transformers>=5.2.0"`。训练时用的是 5.3.0。
- 首次运行会从 Hugging Face 读取 `Qwen/Qwen3.5-0.8B` 和 `nvidia/C-RADIOv4-SO400M`。微调后的参数在 checkpoint 里，但构建模型仍要能读到这两个模型。训练脚本默认 `HF_HUB_OFFLINE=1` 和 `TRANSFORMERS_OFFLINE=1`，第一次下载前请设为 `0`。镜像可用 `HF_ENDPOINT=https://hf-mirror.com`。

仿真环境：

```bash
bash examples/simBenchmarks/LIBERO/eval_files/install_libero.sh
```

装完后把 `LIBERO_HOME` 指到 LIBERO 仓库根目录，`LIBERO_PYTHON` 指到该环境的 python。渲染默认 `MUJOCO_GL=egl`。

## 权重

分片在 [`checkpoints/libero_residual_plus_current/`](checkpoints/libero_residual_plus_current)，`pytorch_model.pt.part00` 到 `part34`。同目录还有 `config.yaml`、`dataset_statistics.json` 和 `restore.sh`。拼回并校验：

```bash
bash checkpoints/libero_residual_plus_current/restore.sh
```

完整文件的 sha256 是 `880866ad017d412bc7f1afa18c2afb0d7c6ae32a8fd2db14ade37ab34f3ba8bd`。

加载器把 checkpoint 路径的上两级目录当作 run 目录，并在那里读取 `config.yaml` 和 `dataset_statistics.json`。路径中必须有一级目录名叫 `checkpoints`。拼好后整理成：

```bash
RUN=playground/Checkpoints/libero_res_cur
mkdir -p "$RUN/checkpoints"
cp checkpoints/libero_residual_plus_current/config.yaml "$RUN/config.yaml"
cp checkpoints/libero_residual_plus_current/dataset_statistics.json "$RUN/dataset_statistics.json"
mv checkpoints/libero_residual_plus_current/pytorch_model.pt "$RUN/checkpoints/pytorch_model.pt"
```

之后使用的权重路径是 `playground/Checkpoints/libero_res_cur/checkpoints/pytorch_model.pt`。统计文件里只有 `franka` 一个键，评测时可以不传 `unnorm_key`。

## 复现评测

两个终端都在仓库根目录执行。下面脚本里的 `STARVLA_DIR` 就是仓库根目录。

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
PORT=6694 \
TASK_SUITE_NAME=libero_spatial \
NUM_TRIALS_PER_TASK=50 \
  bash examples/LIBERO_World/eval_files/eval_libero.sh
```

把 `TASK_SUITE_NAME` 换成 `libero_object`、`libero_goal`、`libero_10` 跑完四个套件。默认种子 7，开局等待 10 步。

## 复现训练

数据是四个 LIBERO no-noops LeRobot 集。配置里的数据根目录是 `playground/Datasets/libero`。

```bash
export STARVLA_DIR="$PWD"
DEST=/path/to/data bash examples/LIBERO_World/data_preparation.sh
ln -sfn "$PWD/playground/Datasets/LEROBOT_LIBERO_DATA" "$PWD/playground/Datasets/libero"
```

对应这次 96.65% 的训练是 `MODE=1`：条件 `residual_plus_current`，只冻结 `vision_encoder`，40000 step，每卡 batch 16，两卡全局 batch 32。

```bash
export STARVLA_DIR="$PWD"
export ENV_PY=/path/to/policy-env/bin
export HF_HUB_OFFLINE=0
export TRANSFORMERS_OFFLINE=0
MODE=1 GPUS=0,1 \
  bash examples/LIBERO_World/train_files/run_pred_residual_unfreeze_vlm.sh
```

`ENV_PY` 是包含 `accelerate` 的 bin 目录。`MODE=2` 和 `MODE=3` 是另外两种动作条件。配置文件是 `examples/LIBERO_World/train_files/compare_pred_residual_1_unfreeze_vlm.yaml`，其中 `video_backend` 为 `torchvision_av`。
