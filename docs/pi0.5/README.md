# pi0.5 VLA

Vision-Language-Action 策略模型（SigLIP So400m/14 视觉塔 + Gemma 前缀/动作双专家 + 10 步 flow matching），
提供 RUABench `ruabench.pi05.v1` 协议服务。

## 获取权重

pi0.5 没有公开的 HF / ModelScope 权重，使用 RUABench 提供的 orbax checkpoint
`ruabench/ckpt/prepared/panda_gripper/pi05`（50×8 动作块），在 openpi / jax 环境中转换为 tinyinfer 格式
（`model.safetensors` bf16 约 6.7 GB、`config.json`、`norm_stats.json`、`paligemma_tokenizer.model`）：

```bash
python tools/convert_pi05_checkpoint.py \
  --checkpoint <orbax params 目录> \
  --assets <含 norm_stats.json 的目录> \
  --tokenizer <paligemma_tokenizer.model> \
  --output D:/work2027/models/pi05-rbench-panda
```

## 启动服务

```bash
python examples/run_pi05_server.py --model-path D:/work2027/models/pi05-rbench-panda --port 8780
```

参数：`--host`、`--port`（默认 8780）、`--device`（`cuda:0`）、`--num-steps`（flow matching Euler 步数，默认 10）。

## 接口

- `GET /metadata`：panda_8dof 契约；
- `POST /infer`：PNG base64 图像 + state + prompt → 50×8 actions；
- `POST /reset`：重置流式 RNG 状态。

## 实测

5070 Ti 16GB：单次推理（10 步）中位数 113.4 ms、均值 117–119 ms（约 8.4–8.5 FPS，`infer` 端到端
wall 与模型推理时间基本一致），权重加载约 2.4 s（OS 页缓存热；冷盘约 7.7 s），显存 allocated
6.28 GiB / reserved 6.41 GiB；与 openpi JAX 参考在同一观测 + 固定噪声下 actions 最大绝对误差
0.0019。

细节见 [docs/plan.md](../plan.md) 第 12 节。
