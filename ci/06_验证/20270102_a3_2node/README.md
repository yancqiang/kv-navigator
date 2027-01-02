# A3 两机（.22/.23）带池候选真机验证 20270102

- 节点：`10.246.63.22`（P0/single/node0）、`10.246.63.23`（D0/node1），用户声明独占
- 方式：严格按候选自带 `steps/` + 引擎脚本，只填 `NODE_IPS` / `MODEL_PATH` / 池目录等环境变量
- 判据：池 `POOL_READY` → 引擎 `/v1/models` 200 → router 200 → warmup 3/3 → 1+1 200（content·reasoning 非空）

| 用例 | 形态 | 池 | 结论 | 原因/证据 |
|---|---|---|---|---|
| `Qwen3.8-Flash-Next/a3_single_node_memcache` | |  | **BLOCKED** | 模型侧 NPU 不支持：vllm/models/qwen4_exp/common/ngram_embedding.py:659 get_accelerator_view_from_cpu_tensor -> ValueError: not supported in npu（池 3 步全部 POOL_READY，失败点在模型构造，与池无关） |
| `Qwen3.8-Flash-Next/ascend_910c_pd_mooncake` | |  | **BLOCKED** | 同模型单机用例已证模型侧不支持：ngram_embedding 走 get_accelerator_view_from_cpu_tensor(UVA)，NPU 未实现（ValueError）。PD 用例同镜像同模型，未单独跑（推断同因） |
| `MiniMax-M3/ascend_w8a8_128k_memcache` | |  | **BLOCKED** | 上游 recipe 依赖投机模型 nv-community/MiniMax-M3-DSpark；共享权重目录没有该模型，VLLM_USE_MODELSCOPE=False 下 vLLM 去 huggingface.co:443 解析，SYN-SENT 挂死（池已 POOL_READY：MetaService 5000/6000 + standalone h0 |
| `MiniMax-M3/ascend_w8a8_dual_node_mooncake` | |  | **BLOCKED** | 同 ascend_w8a8_128k：node0.sh 带 --speculative-config model=nv-community/MiniMax-M3-DSpark，本地无该权重，离线必挂（未单独跑） |
| `GLM-5.3-Flash/ascend_a3_w8a8_single_mooncake` | |  | **BLOCKED** | 池已 POOL_READY（640 GiB = 16 die x 40 GiB，master 9003 / holder 50052 均在）；引擎在 worker 初始化阶段失败：ValueError: Free memory on device (53.85/61.27 GiB) on startup is less than desired GPU me |
| `GLM-5.3-Flash/ascend_a3_w8a8_single_memcache` | |  | **NOT_RUN** | 同 single_mooncake 的显存结论，未单独跑 |
| `GLM-5.3-Flash/ascend_a3_w8a8_pd_memcache` | |  | **NOT_RUN** | 同 single_mooncake 的显存结论，未单独跑 |
| `GLM-5.3-Flash/ascend_a3_w8a8_pd_mooncake` | |  | **NOT_RUN** | 同 single_mooncake 的显存结论，未单独跑 |

证据：`_evidence/`（远端容器日志）、每例 `<模型>/<配方>/result.json`。
