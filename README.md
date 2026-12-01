# Prefill Latency Lab

一个长 prompt 进入服务时，已经在流式生成的请求为什么会停顿？这个项目实现了两种观测方式。在可逐轮检查的 CPU decoder 上，能看到 scheduler 给谁分了多少 token。在 vLLM 服务上，客户端能记录同样的请求何时发出、何时收到输出。

**已完成的实验。** 在单线程 CPU 参考实现中，A 生成第 16 个 token 后插入一个 1024-token prompt。每轮总预算从 1024 调为 128 后，A 在接下来 8 次输出中最长的间隔，从 **23.25 ms 降至 2.71 ms**（7 次配对重复的中位数）。两种配置下 A 在首个混合轮都获得了 1 个 decode token。首轮同时执行的 B prefill 从 1023 个 token 变为 127 个，A 要等到整轮结束才能输出。

![CPU 参考运行中，请求 A 在插入 B 前后的输出间隔](examples/cpu-reference/gaps.png)

图中每条线取该条件的第一个有效重复，本次均为第 0 轮。虚线标记 B 发出的位置；A 单独运行时使用对应触发点。下表汇总全部 42 次试验。CPU 模型为随机初始化的一层 causal Transformer，PyTorch 真实执行注意力、MLP 和 KV 读写。vLLM GPU 结果待测。

| 每轮预算 | B 的输入长度 | A 窗口内最长间隔，中位数 | B 首 token 延迟，中位数 |
|---:|---|---:|---:|
| 128 | A 单独运行 | 0.18 ms | — |
| 128 | 128 | 1.04 ms | 1.37 ms |
| 128 | 1024 | 2.71 ms | 15.80 ms |
| 1024 | A 单独运行 | 0.18 ms | — |
| 1024 | 128 | 1.07 ms | 1.07 ms |
| 1024 | 1024 | 23.25 ms | 23.85 ms |

这里 B 在小预算下也更快。仅凭这组数据，无法区分各 chunk 的算子效率、缓存访问和运行时开销分别贡献了多少。对固定预算的优劣判断限于这个 CPU 实现、请求长度和成对负载。7 次重复足以展示每次实验的原始记录，生产环境的 p99 和 goodput 需要单独的负载实验。

## 在一分钟内核对结论

使用 Python 3.11 或更高版本。在仓库根目录直接读取已保存的数据，仅需 Python 标准库：

```bash
python -m latency_lab steps examples/cpu-reference --budget 1024
python -m latency_lab steps examples/cpu-reference --budget 128
```

第 0 次重复的首个混合轮分别用时 **24.455 ms**（A decode 1，B prefill 1023）和 **1.018 ms**（A decode 1，B prefill 127）。这是单轮执行时间；首页的 23.25 ms 和 2.71 ms 则来自客户端可见间隔的跨重复统计。

[逐轮原始记录](examples/cpu-reference/trials.jsonl) · [完整统计表](examples/cpu-reference/summary.csv) · [机器与软件配置](examples/cpu-reference/meta.json)

## 复现实验

以下命令在新建的 Python 环境中运行。CPU 实验无需下载模型。新测量会写入独立目录，目标目录必须尚未创建。

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m latency_lab cpu --repeats 7 --out runs/cpu-01
python -m latency_lab report runs/cpu-01
```

每次重复先生成 A、B 的 token ID，短 B 取长 B 的前缀。实验在同一重复内复用这些输入，随机打乱三种条件和两档预算的执行顺序。计时从完成预热后开始。每次完成试验立即写入 JSONL；报告可随时从已写入的记录重建。

## 在 vLLM 上做同一个实验

[GPU 实验步骤](docs/vllm.md) 列出了两档服务端启动参数、流式客户端命令和结果检查方法。客户端支持同一 SSE 输出合并多个 token，保留服务返回的请求 ID、各事件的 token 数和时间戳。HTTP 路径已用可控的流式响应测试，实际 GPU 服务端联调和性能测量均待完成。

| 想审查的问题 | 对应实现与测试 |
|---|---|
| 哪个请求先得到预算？A 为何要等 B？ | [CPU 调度与轮末输出](latency_lab/reference.py) |
| 分块 prefill 还能和一次完整前向得到相同的 logits 吗？ | [不同切分下的 KV cache 等价性测试](tests/test_reference.py) |
| A 到达第 16 个 token 时如何并发发 B？ | [vLLM 流式采集](latency_lab/live.py) · [拆包、合包与截断流测试](tests/test_live.py) |
| 时间戳如何变成图上的一个点？失败样本去了哪里？ | [窗口与汇总](latency_lab/traces.py) · [手算样例](tests/test_traces.py) · [绘图](latency_lab/report.py) |

## 如何解释这些数字

- CPU 每请求有独立预分配 KV 缓存，调度器先选 decode，再把剩余预算给 prefill。同一轮内各请求串行执行 PyTorch 算子，轮末统一释放输出。vLLM 使用的 GPU 批处理、kernel 和通信路径需要在实际服务上观测。
- 对 A 记录**相邻有效输出事件的间隔**。从 B 实际开始派发后，第一个结束的间隔也计入窗口，即使它从派发前就已经开始。对照组以 A 首次累计达到触发 token 数的事件为锚。每次重复取之后 8 个间隔的最大值，再在重复间取中位数。完整时间线保留在原始数据中。
- 对 B 记录首次有效输出时间减去派发时间。CPU 使用请求交给调度器的时刻；HTTP 使用进入请求发送调用前的客户端时间。HTTP 数值包含传输和服务排队。
- 一个 SSE 事件可以携带多个 token。客户端用 token ID 数判断触发，用事件到达时间画图。一次 HTTP 派发发生在 A 输出期间，只能证明客户端观测重叠；引擎内部是否同轮执行，需要服务端 trace。
- 原始记录保留失败试验。报告列出总数、有效数和错误数。输出提前结束、缺少 token ID 或接收窗口不足时，该次不会进入延迟统计。命令在出现无效试验时返回非零状态。
