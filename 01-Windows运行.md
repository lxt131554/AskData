# Windows 启动与演示

## 1. 原电脑

在完整解压的 AskData-Final 目录双击 [Start-AskData.cmd](Start-AskData.cmd)。它依次查找当前目录的 .venv、父目录现有 .venv 和 PATH 中的 Python。在本机未指定 OLLAMA_MODELS 且找到已有模型清单时，使用 G:\ollama\model。启动器不会下载模型或调用云端。

- 先检查 Chinook 和四个 ONNX 资产，再复用 127.0.0.1:11436 的本地 Ollama，或启动独立服务。要求模型名为 llama3:8b。空提示预加载完成后再启动 Uvicorn 和前端静态服务。
- 浏览器打开 [本机页面](http://127.0.0.1:5173)，[API 文档](http://127.0.0.1:8001/docs) 和 [健康检查](http://127.0.0.1:8001/health) 在 8001。只绑定回环地址。只提供 frontend/dist 下的页面和资源。
- 停止时在启动窗口按 Ctrl+C。启动器只关闭此次创建的服务，复用的外部 Ollama 不会被终止。不要同时启动两份。
- 命令行演示可运行 `.\Start-AskData.cmd --smoke`。它发送一次本地真实请求，比较 179 并检查会话清理后退出。输出 JSON 的 success、rows、truncated、trace 和 metrics 是主要检查点。

## 2. 新电脑

建议解压到短路径，例如 D:\AskData-Final。使用 64 位 Python 3.10.11 和 SQLite 3.40.1 的组合完成了验收。SQLite 至少要支持 3.37 的 table_list。使用 PowerShell，从解压根目录运行，无需激活虚拟环境。

```powershell
py -3.10 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements-win-py310.lock
& $py -m pip check
& $py -B -S acceptance/verify_release.py
& $py -B acceptance/demo_offline.py
```

[锁定清单](requirements-win-py310.lock)包含本次 Windows Python 3.10 运行和测试使用的 64 个直接及传递依赖。核对版本请看 [14 个直接依赖](requirements-p21.txt)。原 requirements-local.txt 为范围版本，requirements.txt 还带历史 Chroma 和 Sentence Transformers 路线，最终 ONNX 启动不依赖这两个可选包。本机用现有安装包构造了隔离环境，没有从公网重装验证所有版本的可下载性。

[前端依赖](frontend/package.json)及[锁文件](frontend/package-lock.json)与构建物一起提供。直接启动无需 Node。自行重新构建才需要 Node.js 和 npm，实测为 24.12.0、11.6.2，React 19.2.7、Vite 8.1.4。重建请选择工作副本，以免改变冻结文件。

安装本机 Ollama 后，在模型服务运行的环境中用 `ollama list` 查看模型。已有 llama3:8b 可以直接用。缺失时可用 `ollama pull llama3:8b` 获取本地权重，此操作需要联网、磁盘空间和相应模型许可。若模型位于自定义目录，运行前设置 `$env:OLLAMA_MODELS` 指向含 manifests 和 blobs 的目录。使用已有的本地模型，不要改为远程模型。然后运行下列一行。

```powershell
.\Start-AskData.cmd
```

脚本设置 ASKDATA_OFFLINE=1，禁止从 .env 或环境读取云端凭据。ASKDATA_LOCAL_MODEL=llama3:8b 优先于角色配置并禁用后备，ASKDATA_LOCAL_PORT=11436。ASKDATA_RETRIEVER=onnx，OLLAMA_NO_CLOUD=1，独立启动的 Ollama 上下文长度 4096、并行度 1。启动脚本使用固定演示模型与主库，保留显式 SQL 权限、资源限制和请求预算环境变量。用原始 Uvicorn 命令单独启动时，不能只设置 OFFLINE，它不会自动选中本地模型。

## 3. 数据库、检索与模型配置

主库 [data/chinook.db](data/chinook.db) 已有 11 张业务表、64 个字段、3503 首曲目。无需导入或迁移。应从当前目录运行，避免 DB_PATH 的相对路径解析到其他位置。如果数据库缺失或哈希不同，恢复原压缩包中的同名文件，先做校验。backend/schema/init_db.py 创建的是另一个小样例库 data/askdata.db，不能用它恢复 Chinook。

首次请求触发 parse_db 和 LocalIndex。前者只读解析元数据、外键、样本与统计，后者在进程内建立 BM25 和向量索引。修改库或权限后重新启动。两套 ONNX 分别为 all-MiniLM-L6-v2 和 ms-marco-MiniLM-L6-v2，冻结版本与摘要见 [download_models.py](evaluation/download_models.py)。资产齐全时无需下载。旧式 Chroma 索引器无需运行。

原版 [config.py](config.py) 还保留 OpenAI、DeepSeek、北京百炼的角色配置，分别对应 OPENAI_API_KEY、DEEPSEEK_API_KEY 和 DASHSCOPE_API_KEY。只有 ASKDATA_PROVIDER=dashscope 是这里实现的显式云端固定选项，模型固定 deepseek-v4-pro。默认角色名未在本轮重新验证。**本版运行不需要任何 API Key**，切勿把聊天、密钥或 .env 放进归档。真实云请求会发送问题、Schema 样本及部分结果，可能计费。本次没有执行。

## 4. 演示与排查

### 无生成模型也能验证

```powershell
& $py -B acceptance/demo_offline.py
```

演示真实 ONNX 检索、显式给定端点的 BFS、固定 SQL 只读执行、拒绝越权列与写入、截断、指纹和零预算。输出应包含 Invoice.Total、桥表 Album / Track / InvoiceLine 和 179。这里没有生成 SQL。对照 [demo.txt](acceptance/demo.txt)。

### 服务已启动时从另一个 PowerShell 发送问题

```powershell
$q = 'How many invoices had a total above the average of all invoices?'
$body = @{question=$q} | ConvertTo-Json
$r = Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8001/query' -ContentType 'application/json' -Body $body
$r | ConvertTo-Json -Depth 8
Invoke-RestMethod 'http://127.0.0.1:8001/metrics'
```

本例核算 SQL 如下，外层统计行数，内层只算平均值，金额相等的行不计入。

```sql
SELECT COUNT(*) FROM Invoice
WHERE Total > (SELECT AVG(Total) FROM Invoice);
```

第二个练习是 `How many tracks are there?`，参考值 3503，来自数据库直接核算。第三个练习是“查看 U2 各专辑最后开票日期”，用[多表案例](02-实验与简历.md)中的 T054 轨迹做对照。后两题没有在这次本地模型验收中计分。

|现象|先检查什么|
|---|---|
|缺包或无法加载 ONNX|确认运行的解释器、锁文件、.models 下四个文件和 x64 运行库。不要用空文件代替模型|
|本地模型找不到|确认 ollama 在 PATH、OLLAMA_MODELS 可读、服务实际监听 11436，检查该服务的 /api/tags|
|端口冲突|8001 或 5173 有占用时直接退出。先查明已有服务，不要强行关闭未知进程|
|页面能打开但问数失败|检查 /health，再看响应 success、exit_reason、trace 最后一阶段、重试与估计 Token。HTTP 200 仍可表示业务失败|
|冷启动超时|查看空闲内存与显存、推理服务负载。本地启动器将规划单次超时设为 55 秒，仍受整请求 90 秒约束。不要把失败解释成零行|
|需要权限演示|启动前设置 `$env:ASKDATA_SQL_ALLOWLIST='{"Invoice":["Total"]}'`，重启后只授权 Invoice.Total。演示结束用 `Remove-Item Env:ASKDATA_SQL_ALLOWLIST` 恢复该终端的默认值|

重建前端时在副本执行以下命令。前端和 API 使用同一台机器。

```powershell
Set-Location frontend
npm.cmd ci --ignore-scripts --no-audit --no-fund
$env:VITE_ASKDATA_API = 'http://127.0.0.1:8001'
npm.cmd run build
npm.cmd run lint
```
