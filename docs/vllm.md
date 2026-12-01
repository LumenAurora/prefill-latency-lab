# 在单张 GPU 上验证长 prefill 的影响

服务端接口参考 vLLM 0.20.0，示例选用 Qwen2.5-1.5B-Instruct。使用可用的 Linux GPU、可容纳模型和 KV cache 的显存，以及可访问的模型权重。客户端仅需 Python 3.11+ 与仓库的 requirements.txt。仓库内已保存的是 CPU 实测，以下为待执行的 GPU 实验协议。[vLLM 服务参数](https://docs.vllm.ai/en/v0.20.0/cli/serve/) · [流式 completion 协议](https://docs.vllm.ai/en/v0.20.0/serving/openai_compatible_server/)

## 在 Slurm 集群上一次提交两档预算

在登录节点准备好客户端依赖、vLLM 环境和完整的模型快照，使计算节点能从共享文件系统读取它们。先激活该环境，再从仓库根目录提交。示例使用单卡 debug 队列、4 个 CPU 核和 50 分钟时限；模型路径和 revision 替换为实际值。

```bash
python jobs/single_gpu.py /path/to/model --revision MODEL_COMMIT --plan
sbatch jobs/single_gpu.py /path/to/model --revision MODEL_COMMIT
```

第一条只打印两组服务端与探针命令。第二条在同一次 GPU 分配中依次运行 512 和 2048 两档预算。权重从本地读取，服务只监听计算节点的回环地址。每次先核对服务返回的模型名，再开始预热和采集。结果写入 `runs/slurm-作业号/`，其中 `environment.json` 记录 GPU 型号、模型 revision 和软件版本，两份服务端日志用于排查启动失败。需要反转运行顺序时追加 `--budgets 2048 512`。

## 1. 固定服务配置

在 vLLM 服务端环境运行。示例使用同机客户端，关闭 prefix caching，避免重复输入跨轮复用。记录 GPU 型号、驱动、vLLM 版本、模型 revision 和实际启动参数。两档服务顺序使用同一张空闲 GPU，重复整组实验时可以交替启动顺序。

```bash
MODEL=Qwen/Qwen2.5-1.5B-Instruct
vllm serve "$MODEL" --host 127.0.0.1 --port 8000 \
  --max-model-len 8192 --max-num-seqs 16 --max-num-batched-tokens 512 \
  --enable-chunked-prefill --no-enable-prefix-caching
```

如使用本地权重路径，可传入该路径并用 `--served-model-name` 固定对外名称。命令中的 `--max-num-batched-tokens` 改为 2048 并重启，得到第二档配置。启动时把日志保留下来，核对设备、模型版本和最终配置。标准调度参数含义可对照[分块 prefill 文档](https://docs.vllm.ai/en/v0.20.0/configuration/optimization/)。

## 2. 运行流式探针

另开终端，在本仓库根目录运行。将 server tag 改为实测机器标签。这里的 `--budget` 只给记录打标签，改变预算必须在服务端重启生效。每档运行 7 轮；每轮按确定性随机顺序运行 A 单独、短 B、长 B 三个条件。正式计时前先用短 B 和长 B 各预热一次。

```bash
python -m pip install -r requirements.txt
python -m latency_lab live --model Qwen/Qwen2.5-1.5B-Instruct \
  --server-tag "GPU-model_vllm-0.20.0" --budget 512 --repeats 7 \
  --out runs/vllm-512

# 在 2048 预算的服务启动后执行
python -m latency_lab live --model Qwen/Qwen2.5-1.5B-Instruct \
  --server-tag "GPU-model_vllm-0.20.0" --budget 2048 --repeats 7 \
  --out runs/vllm-2048
```

A 输入 128，输出 64；在 A 首次累计收到至少 16 个 token ID 时派发 B。B 输入 128 或 4096，输出均为 32。发送的是固定范围内的 token ID 数组，保证两组输入长度可控；本实验评估服务时延，生成内容不参与评分。外部服务可用 `--url` 指定，鉴权通过环境变量 `VLLM_API_KEY` 传入。跨机器时客户端读数包含网络路径。

## 3. 从时间线查回引擎

1. 比对各目录的 `meta.json`、`summary.csv`、`gaps.png`。先核对有效样本数，再比较长 B 与短 B 的差异，以及 512 与 2048 的差异。打开 `trials.jsonl` 检查 B 的实际派发时间与 A 的输出事件。若触发时 A 的输出已经在传输缓冲中，服务侧可能没有重叠。
2. 选择一个能稳定复现的条件，用同一负载另外采集服务端 trace；保留未开启 profiler 的性能数字。通过响应中的 `response_id` 和服务端记录建立关联。GPU 和客户端的绝对时间戳需要对齐才能相减。[vLLM profiling](https://docs.vllm.ai/en/v0.20.0/contributing/profiling/)
3. 检查卡顿轮次里 A 是否得到 decode 预算、B 分得多少 prefill、该轮持续多久。若时延主要发生在入队前后，再查看队列、prefill 时间和抢占计数。将观测写进实验报告，并附上一组足以推翻原解释的对照。[vLLM 调度器源码](https://docs.vllm.ai/en/v0.20.0/api/vllm/v1/core/sched/scheduler/) · [服务端指标](https://docs.vllm.ai/en/v0.20.0/usage/metrics/)

两条请求的实验给出单次干扰及其发生条件。要报告 goodput，需要另做持续到达率实验，预先指定 TTFT、TPOT 门槛，并把失败请求计入总数。[vLLM 在线 benchmark](https://docs.vllm.ai/en/v0.20.0/cli/bench/serve/)
