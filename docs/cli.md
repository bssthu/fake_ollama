# fake-ollama CLI 使用说明

以下参数对应主服务入口 `python -m fake_ollama` 和安装后的 `fake-ollama` 命令。
模型调用脚本见 [scripts/README.md](../scripts/README.md)，伴生服务有各自的启动入口。
命令从仓库根目录执行；安装成 wheel 后也可在自己的工作目录运行，并指定配置文件。

```powershell
.\.venv\Scripts\python.exe -m fake_ollama --help
.\.venv\Scripts\python.exe -m fake_ollama --config .\config.json
```

POSIX 环境将 Python 路径替换为 `.venv/bin/python`。`--help` 只打印帮助，不启动监听器或模型。

## 配置与监听

| 参数 | 默认值 / 行为 |
| --- | --- |
| `--config PATH` | 优先于 `FAKE_OLLAMA_CONFIG`；两者未设置时查找当前工作目录的 `config.json` |
| `--admin-host HOST` / `--admin-port PORT` | 覆盖配置中的 Admin 地址 / 端口；代码默认 `127.0.0.1:21433` |
| `--dashboard-host HOST` / `--dashboard-port PORT` | 覆盖 Dashboard 地址 / 端口；代码默认 `127.0.0.1:21432` |
| `--playground-host HOST` / `--playground-port PORT` | 覆盖 Playground 地址 / 端口；代码默认 `127.0.0.1:21431`，但页面默认禁用；明确传 `--playground-port` 还会启用 Playground |

CLI 覆盖只用于本次启动，命令本身不修改配置文件。在 Admin 中保存当前配置时，覆盖后的值也可能被保存。
单独传 `--admin-port` / `--dashboard-port` 不会把已禁用的监听器重新启用；开关在 JSON 中设置。
没有 `--host`、`--port`、`--external-host`、`--external-port` 或后台守护启动参数。
模型接口通过 `ollama_interfaces` / `api_interfaces` 数组配置，所有启用监听器的端口必须不同。

配置加载器不自动读取 `.env`。指定文件不存在、文件为空或未找到默认文件时，会使用代码默认配置：
Admin、Dashboard 和空模型列表的 Ollama 接口启用，API 接口列表为空，Playground 禁用。
此时没有可用上游模型；通常应先复制并填写 [config.json.example](../config.json.example)。
格式错误或字段验证失败会阻止启动。相对配置路径和日志路径相对启动工作目录解析，`--config` 不会切换工作目录。

```powershell
# 在本机启用 Playground；免填 API key 还需存在绑定回环的匿名模型接口
python -m fake_ollama --config .\config.json --playground-port 21431
```

本机 Admin / Dashboard 在未设置管理 token 时可直接打开，页面自动取得管理会话凭据。
模型接口 token 与 `management_access_tokens` 分开；远程管理必须设置管理凭据。
匿名模型接口仍校验 Host、实际端口和浏览器来源。详细访问条件见 [README 安全提示](../README.md#安全提示)。

## 日志

| 参数 | 默认值 / 行为 |
| --- | --- |
| `--log-level LEVEL` | `info`；常用 `debug`、`info`、`warning`、`error` |
| `--log-file PATH` | `logs/fake_ollama.log`；同时向终端输出运行日志 |
| `--no-log-file` | 禁用运行日志文件；终端输出保留，优先于 `--log-file` |
| `--request-data-log-file PATH` | `logs/fake_ollama.requests.jsonl`；记录已授权模型请求 / 响应的有限正文预览 |
| `--no-request-data-log` | 禁用正文预览日志，优先于 `--request-data-log-file` |
| `--privacy-mode` | 隐私模式，默认关闭；关闭内容及运行日志文件，要求受支持链路通过内存处理会话内容，拒绝未验证后端；优先于两个日志文件路径参数 |

本次启动不希望将 API 调用内容记入日志文件时：

```powershell
python -m fake_ollama --config .\config.json --privacy-mode
```

运行日志中的上游报错也可能包含调用内容，因此隐私模式同时关闭运行日志文件。
该开关仅对本次进程及其代管的文件捕获生效，不写入配置；已有日志文件保留原样，重启时不传参数即恢复默认日志行为。
状态经 `FAKE_OLLAMA_PRIVACY_MODE` 传入代管 Python 进程，不能通过页面请求关闭。Playground 和 Dashboard 都显示实际状态。语音全程内存处理，普通 OCR 采用内存图像及请求结果通信；字幕导出和 Dashboard 历史写入被禁用。未完成无落盘适配的外部服务、媒体工作流、Jev 复核及自定义启动参数会被拒绝，不会悄悄退回临时文件。

OpenAI 和 Anthropic 聊天接口共用同一套后端检查，流式请求也在开始输出前校验。标准本机 llama.cpp 需要可直接启动的模型路径。网关按实际启动参数校验，清除子进程继承的 `LLAMA_*` 环境选项，直连回环地址，并在发送请求头之前核对 TCP 连接属于受管进程。图像、音频和视频应作为内联数据传入。Admin 和 Playground 的模型探测在此模式下返回 409。

图片、视频和音乐生成在解析上传表单前返回 409。使用受支持本机模型的 H3 Context-IR 规划仍可上传参考图，上传在内存中解析，沿用服务的请求大小限制。

使用项目提供的 Windows Strata 部署时，`qwen4-35b-a3b` 也支持隐私模式下的文本和工具对话。Cherry Studio 可沿用普通模式的 OpenAI 兼容地址和模型 ID。此版本 Strata 的视觉处理需要图片临时文件，隐私模式会在开始流式输出前拒绝带图请求。详见 [Qwen4 Strata 接入说明](../services/qwen4_strata/README.md)。

此保证针对应用与受管组件保存会话内容；Windows 分页、休眠、崩溃转储、浏览器自身缓存和调用者的终端重定向需要独立管理。专用本机启动脚本 `scripts/run_ocr_playground.py` 也接受同一个 `--privacy-mode` 参数，仍只监听 `127.0.0.1`。

两种日志独立开关。仅指定 `--no-log-file` 仍会写请求正文预览；若要同时关闭两者：

```powershell
python -m fake_ollama --no-log-file --no-request-data-log
```

正文预览最多 64 KiB，敏感认证头会脱敏；prompt、工具参数、输出和媒体片段仍可能出现在正文中。
日志格式、轮转与请求体限制见 [请求数据日志](../README.md#请求数据日志)。

## 保存、重启与停止

CLI 没有 `reload` / `stop` 子命令，也不会因为文件修改而自动重载。
通过 Admin 的 Save & Reload 提交配置；检查响应中的 `saved`、`applied` 和 `restart_required`。
监听器的 host / port / 启用状态变更需要重启，保存成功不表示新端口已经监听。
后续重载以提交的 JSON 为准，不重新执行本次启动时的 CLI 参数覆盖。

在运行主服务的终端使用 Ctrl+C 请求退出。网关会取消排队任务，并按所有权规则清理自己管理的后端；
外部服务不会仅因配置了 `stop_command` 就被接管。长流、在途推理或清理失败可能影响退出时间，
详见 [热重载与运行时安全](../README.md#热重载与运行时安全)。

Mage-VL 的独立停止命令是 `services/mage_vl/scripts/stop.ps1`，它自动携带该实例的停机凭据；
它不是主服务的停止命令。部署路径、自定义端口和限制见 [Mage-VL 文档](../services/mage_vl/README.md)。
