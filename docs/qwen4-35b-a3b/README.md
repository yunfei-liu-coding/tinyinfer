# Qwen4-35B-A3B

MoE + 线性注意力混合文本模型（40 层：30 层 GatedDeltaNet + 10 层全注意力，256 路由专家 top-8 + 1 共享专家，
mHC 4 流残差，PLE 哈希 n-gram 嵌入），直接加载 msModelSlim W4A8 预量化 checkpoint，按显存自动按层切分到多卡。

## 下载模型

ModelScope `Eco-Tech/Qwen4-35B-A3B-w4a8`（14 个 shard，共 48.9 GB：语言权重 21.2 GB + PLE 表 23.0 GB int8）：

```bash
modelscope download --model Eco-Tech/Qwen4-35B-A3B-w4a8 \
  --local-dir D:/models/Qwen4-35B-A3B-w4a8 --max-workers 12
```

checkpoint 内 `mtp.*`、`model.visual.*`、`self_attn.indexer.*` 不加载。

## 运行

```bash
python examples/run_qwen4.py --prompt "用一句话介绍杭州。" --max-new-tokens 128
python examples/run_qwen4.py --prompt "用一句话介绍杭州。" --reasoning-effort off --max-new-tokens 64
python examples/run_qwen4.py --raw-prompt --prompt "The capital of France is" --max-new-tokens 16
```

参数：`--model-path`（默认 `D:\models\Qwen4-35B-A3B-w4a8`）、`--devices`（默认 `cuda:0,cuda:1`）、`--prompt`、
`--system`、`--raw-prompt`（不走 chat template）、`--reasoning-effort off|low|high|xhigh`（默认 `low`，
tokenizer 的 chat template 默认 `high`）、`--max-new-tokens`、`--temperature`、`--top-k`、`--top-p`、`--seed`、
`--verbose`。tokenizer 优先从 `tokenizer-compat/` 子目录加载；EOS 取 `generation_config.json` 的
`[248046, 248044]`；结束打印生成文本、tok/s 与各卡显存。

## 性能优化

贪心 decode 默认走 CUDA Graph（每个设备分组各捕获一个图，含 embed / 各层 / mixer / lm_head / argmax）：
PLE 的 n-gram 哈希与 mmap gather 在 CPU 侧完成、经 pinned buffer 异步 H2D，位置 / `seq_lens` / 嵌入缓冲
每步在图外更新；全注意力用 `fused_qk_gemma_rmsnorm_rope_gate`，mHC 用 `fused_hc_mix`，T=1 MoE 用静态
block layout 跳过 `moe_align_block_size`，rotary 缓存预建静态查表（无逐层 GPU 同步）。采样
（`--temperature > 0`）与 CPU 设备走 eager 路径。

同时优化了 tinyops 两个 decode 热点内核：`grouped_gemm_w4a8` 改为协作合并载入 + 寄存器预取（gate_up
89 → 32 µs、down 25 → 13 µs），`causal_conv_decode` 按通道分块铺开 grid（23–27 → 10 µs）。

合成权重基准（真实配置、双卡、stub PLE）：优化前 decode 53.2 ms/tok（18.8 tok/s），优化后 CUDA Graph
约 16.7 ms/tok（59–60 tok/s），与 eager 逐 token 一致。

真实 checkpoint 实测（14 shard，加载约 17.4 s；3080 Ti 12GB + 5070 Ti 16GB，16 / 24 层切分）：CUDA Graph
贪心 decode 50–56 tok/s（含 graph 捕获的 128 token 端到端约 48–51 tok/s）；显存 allocated 8.33 / 11.97 GiB、
峰值 9.24 / 12.86 GiB；PLE 表常驻宿主机 mmap。`--reasoning-effort off` 示例输出：
"杭州是一座将千年江南韵味与现代都市活力交融的城市，以西湖的诗意山水、深厚的南宋文脉和蓬勃的数字经济而闻名于世。"

## 说明

- PLE n-gram 表（128 个 shard 的 int8 权重 + group-32 scale）常驻宿主机 mmap，不占显存；
- 全注意力 q/k/v 投影为 int8 W8A8，路由专家为 int4（加载时重打包为 tinyops AWQ int4 走 `grouped_gemm_w4a8`），
  其余权重（o_proj、共享专家、GDN、mHC、router、norm、embed、lm_head）为 bf16；
- 仅支持单序列文本生成；序列长度上限 2051（QSA 稀疏索引器路径未实现，超过报错）；
- 2 卡（如 3080 Ti 12GB + 5070 Ti 16GB）按显存自动切分（16 / 24 层）。

细节见 [docs/plan.md](../plan.md) 第 20 节。
