# Qwen4-35B-A3B Heretic V2 · NInfer

在 Windows 的 RTX 4090 上用原生 CUDA 运行 IQ4_XS + DFlash2。无需安装 WSL、修改虚拟化选项或关闭 VMware。普通模式和隐私模式共用模型 ID `qwen4-35b-a3b-uncensored-fast`。

## 本地文件

将下列文件放入 [网关配置示例](config.windows.json) 中的 `cwd` 目录。默认目录为 `J:/Projects/LLM_Models/Qwen/Qwen4-35B-A3B-Heretic-V2-NInfer`。

* [Heretic V2 模型与配套表](https://huggingface.co/SPK1337/Qwen4-35B-A3B-Uncensored-Unsloth-NInfer-v3/tree/90e94092bf08e550d01f818684965bc9725ed8db) 使用 `Qwen4-35B-A3B-Heretic-V2-UD-IQ4_XS-MTP1207-Q5_K-DFlash2-Q8_0-Vision.ninfer` 和 `Qwen4-Engram-IQ4_NL.ninfer`，总计约 33.48 GB。DFlash2 已包含在主文件中。
* 从 [NInfer RTX 4090 v0.1.21](https://github.com/spk-c/ninfer-all-rtx4090/releases/tag/rtx4090-v0.1.21) 下载 `ninfer-windows-x64-cuda13.4-sm89-dc9828dc5d1b.zip`，核对发布页的 SHA-256，解压到 `runtime/` 并保留压缩包内的顶层目录。

将示例中的目标和配置分别追加到 `generic_openai_targets` 和 `model_profiles`，只在需要的 API 接口中加入 `exposed_models` 条目。项目位置改变时同步修改启动及停止命令中的 Python 和脚本路径。首次请求会启动本机后端，空闲 5 分钟后网关调用其关闭接口释放资源。

## 隐私模式

在项目根目录用 `.\.venv\Scripts\python.exe -m fake_ollama --config config.json --privacy-mode` 启动网关。OpenAI Chat Completions、Anthropic Messages 和 Playground 均支持文本、流式输出、工具及内嵌图片。请直接传入 Base64 图片，例如 PNG、JPEG 或 WebP。外部图片链接、文件路径和视频会在推理前被拒绝。

隐私模式仅识别上述版本和示例中的本机启动方式。保持 `127.0.0.1:21495`、模型 ID、启动和停止命令格式不变。网关自行启动隔离进程，每次冷启动都会校验运行包清单、程序和 DLL。会话缓存留在内存中，不启用请求日志、磁盘 KV 或前缀缓存文件。网关验证连接归属，使用独立的内部密钥请求推理和关闭服务，跳过普通启动脚本的临时状态文件。密钥通过原生程序的启动参数传入，有权限查看进程命令行的本机用户可能看到它们。系统分页、崩溃转储等限制见[网关说明](../../README.md)。

## 显存与上下文

上下文为 131,072 token，输入、工具定义、思考和回复共享窗口。一次只执行一个请求。专家权重、配套表和部分 KV 缓存在系统内存中。图像编码按需借用工作区，每张图最多合并为 512 个视觉 token。

[两种模式共用的启动参数](../../fake_ollama/ninfer.py) 读取 GPU 0 当前已用显存，按整卡 20 GiB 的目标预留 10 GiB 给模型的其他分配，剩余额度中最多使用 7,800 MiB 作为专家缓存。这个预算在启动时计算。其他软件之后新增的显存占用仍会计入整卡总量，卸载后再次启动会按当时余量重算。
