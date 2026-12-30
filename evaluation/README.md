# 在本机运行 AskData 和复现实验

先看[消融报告](../docs/二次开发与消融实验.md)和[逐题表](results/逐题对照.csv)。只想看一个能解释的案例，可以在表里筛选 Llama 3 8B 和 T030，横向看两条 SQL 与返回的客户编号，再用 T042 检查自己的推论。整套评测从项目根目录执行，数据库路径相对于工作目录。

## 1　先验证数据与代码

当前机器已建 `.venv`，有两个经过 SHA-256 校验的 ONNX 模型和本机 Gemma 的副本。虚拟环境借用了本机 Python 的部分系统包。换机器请新建独立环境，勿复制虚拟环境。使用 Python 3.10+、SQLite 3.37+。这次环境和源码签名见 [manifest.json](results/manifest.json)。

```powershell
Set-Location -LiteralPath 'I:\简历\Project\AskData-main'
$env:PYTHONUTF8='1'
$py = '.\.venv\Scripts\python.exe'
# 仅在新机器或空环境执行下面两行
# python -m venv .venv
# & $py -m pip install -r requirements-local.txt
& $py -B -m pytest -q tests -p no:cacheprovider
& $py -B -m evaluation.verify
```

这两项无须 LLM 和 API Key。verify 只读源库，复算题库、对照执行器、重放修复与故障、运行 FastAPI 模拟负载和权限探针。定向反例写入内存数据库。每次实验覆盖对应名称的结果，重新实验前另存要保留的 [results](results/) 目录。不要对业务私库运行本套基准，脚本核对 Chinook 哈希。项目只附带这一份主库。

## 2　启用本地检索

```powershell
$env:ASKDATA_RETRIEVER='onnx'
& $py -m evaluation.download_models
& $py -m evaluation.retrieval
& $py -m evaluation.controls
```

首次缺文件时从 Hugging Face 下载约 183 MB 的固定版本权重和分词器，仅下载公开文件，已有文件直接校验。CPU 使用 ONNX Runtime。原 Chroma 路线仍由 `requirements.txt` 和 `backend/schema/indexer.py` 提供，本次因本机 PyTorch 动态库加载失败，没有运行该路线。ONNX 对同库字段向量做精确余弦检索，不能把本次榜单标成 Chroma 压测。更改数据库或元信息后重启进程让缓存失效。

## 3　运行本地模型与 API

本次使用 Ollama 0.40.3，GPU 为 RTX 2060。模型角色都指向同一台机器的同一个模型。先启动模型服务，在新 PowerShell 中执行以下命令。仅绑定回环地址。完成后可在该终端按 Ctrl+C 关闭。

```powershell
Set-Location -LiteralPath 'I:\简历\Project\AskData-main'
$env:OLLAMA_MODELS = (Resolve-Path '.models\ollama').Path
$env:OLLAMA_HOST = '127.0.0.1:11436'
$env:OLLAMA_NO_CLOUD='1'
$env:OLLAMA_NUM_PARALLEL='1'
$env:OLLAMA_CONTEXT_LENGTH='4096'
& 'G:\ollama\ollama.exe' serve
```

上面默认使用本机项目内的 Gemma 3 1B。复现 Llama 3 8B 时可使用已有的本机 Ollama 和 `llama3:8b`，指定它实际监听的端口。本次另起端口 11437，使用从本机模型库复制且逐条校验的临时模型，实验后清理该约 4.66 GB 副本，原模型仍在 G 盘。下列步骤可以在项目内重建模型副本，针对当前机器的布局，先确保磁盘空间足够。不要修改原模型目录。其他机器可自行预置对应版本后使用已有端口。

```powershell
# 可选，在另一个终端从项目根目录运行
$env:OLLAMA_MODELS = (Resolve-Path '.models\ollama').Path
& .\.venv\Scripts\python.exe -m evaluation.stage_model 'G:\ollama\model' llama3:8b
$env:OLLAMA_HOST='127.0.0.1:11437'
$env:OLLAMA_NO_CLOUD='1'
$env:OLLAMA_NUM_PARALLEL='1'
$env:OLLAMA_CONTEXT_LENGTH='4096'
& 'G:\ollama\ollama.exe' serve
```

回到运行测试的终端，保留 `$py` 和 `ASKDATA_RETRIEVER`。以下命令用本地模型执行真实问数。未设置本地模式时应用沿用原来的云端路由，可能传送问题、字段样例及结果并产生费用。此处无需创建 .env、填写密钥或配置备用服务。

```powershell
$env:ASKDATA_RETRIEVER='onnx'
$env:ASKDATA_LOCAL_MODEL='gemma3:1b'
$env:ASKDATA_LOCAL_PORT='11436'
& $py -m backend.core.llm
& $py -m backend.validation.full_repair 'How many invoices had a total above the average of all invoices?'
& $py -m uvicorn backend.main:app --host 127.0.0.1 --port 8001
```

T008 的参考答案为 179。模型可能答错。访问 http://127.0.0.1:8001/docs ，用 POST /query 提交 `{"question":"How many tracks are there?"}`，检查 `success`、`exit_reason`、`sql`、`rows` 和 `truncated`。也可在新终端运行 React，当前机器已安装依赖。

```powershell
Set-Location -LiteralPath 'I:\简历\Project\AskData-main\frontend'
# 新机器先执行 npm.cmd ci --ignore-scripts --no-audit --no-fund
$env:VITE_ASKDATA_API='http://127.0.0.1:8001'
npm.cmd run dev -- --host 127.0.0.1 --port 5173 --strictPort
```

打开 http://127.0.0.1:5173 。GET /health 只检查接口存活。GET /metrics 是进程内 JSON 汇总。POST /query 返回 X-Trace-Id 和随机 X-AskData-Session，持后者可 GET 或 DELETE /session。没有鉴权，限本机演示。会话只记录请求编号、状态、用时和修复轮次，最多 128 个会话、每会话 5 条，最后一次完成查询后 30 分钟过期，刷新网页会丢失当前页面令牌。查询彼此独立。精简 CLI `backend.pipeline` 只运行到 SQL 执行，不含语义判断与摘要。

## 4　重新测两套模型

先停止上面的 API，避免并发影响耗时。这里两组命令假定两个标签在各自的服务中已可见。若使用单个已有服务，将两处端口改为该服务所在端口。不要在同一 GPU 上并行跑两套实验。

```powershell
$env:ASKDATA_RETRIEVER='onnx'
$env:ASKDATA_LOCAL_MODEL='gemma3:1b'
$env:ASKDATA_LOCAL_PORT='11436'
& $py -m evaluation.generate
& $py -m evaluation.agent
$env:ASKDATA_LOCAL_MODEL='llama3:8b'
$env:ASKDATA_LOCAL_PORT='11437'
& $py -m evaluation.generate
& $py -m evaluation.agent
& $py -m evaluation.paired
& $py -m evaluation.audit_matches
& $py -m evaluation.api_smoke
& $py -m evaluation.manifest
```

- `generate` 对每题交替先后次序做两次单轮请求，模型温度 0、seed 42、最多生成 320 个 token、上下文 4096。仅将问题与图送入模型，不输入题号、答案或目标表。两个模型合计 240 次计分请求，预热另计。P95 从生成请求前到返回并执行完 SQL，排除检索和预热。
- `agent` 逐题执行完整 `run_with_validation`，每个模型 60 个问题。温度 0，使用本地 JSON Schema 约束规划和判定，保留真实超时、失败、修复与摘要。P95 包含失败、首次加载和执行流程，不含浏览器、HTTP API 与排队。计分对象为返回的数据行，不评自然语言摘要。原版云端多角色未实测。
- `retrieval`、`generate`、`agent` 支持 `--split dev`。后两者支持 `--resume`，只在模型权重、代码、配置、题库都未变化时续跑。切换模型或调整参数后从头运行。开发集用于调试，报告数字来自 test。重测会有数值及耗时波动。
- `paired` 要求两模型全量结果齐全，逐题核对候选与调用版本，重放记录中可执行的 SQL 并导出带 BOM 的中文 CSV。空白 SQL 表示该记录没有保留可供展示的语句。每格最多展示 5 行，计分仍使用完整返回值。
- `audit_matches` 针对观察到的 SQL 设计 8 个定向扰动，只在项目 `.runtime` 的临时副本上作变更，重新执行模型 SQL 全程走只读执行器。结束时销毁临时库。与预设的 5 个错误 SQL 回归实验分开计数。
- `api_smoke` 用实际 Llama 3 8B 通过进程内 FastAPI TestClient 复查 T008 和 T011，检查会话读写与清理，产出 api_repeat.json。首次单独复查 T011 的记录保留在 api_smoke.json。额外请求均不并入测试集。
- `manifest` 记录当前文件校验和及环境信息。它不能替代 Git 提交或证明旧记录来自当前代码，应在同一轮全部实验结束后运行。

## 5　关键配置和安全边界

默认参数见 [.env.example](../.env.example)。改动进程环境变量后重启 API。复现报告需保持默认限制且不设置 SQL 白名单，使用随附公开样例库。授权示例可在单独的测试终端执行。

```powershell
$env:ASKDATA_SQL_ALLOWLIST='{"Track":["TrackId","Name","AlbumId"],"Album":["*"]}'
& $py -c "from backend.sql.sql_executor import execute_sql as q; print(q('SELECT COUNT(*) FROM Track')); print(q('SELECT Composer FROM Track LIMIT 1'))"
Remove-Item Env:ASKDATA_SQL_ALLOWLIST
```

预期第一条返回 3503，第二条返回 sql_policy。空对象禁止表读取，未配置时允许主库普通表。授权控制查询和发送到模型的图字段，索引由可信进程读取整库生成。元信息、样本、字段名、执行结果和日志都应按来源审查。没有用户级鉴权、行级权限、私库脱敏或进程隔离。配置备用云模型表示允许转发数据到另一个模型，需另行评估。
