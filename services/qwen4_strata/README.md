# Qwen4-35B-A3B · Strata

此配置适用于 Windows x64 和 24 GiB NVIDIA 显卡。Balanced 权重搭配使用系统内存的 Q8 PLE 查找表，启用 MTP 和视觉组件。上下文为 32,768 token，每次处理一个请求，空闲 5 分钟后由网关回收。网关的加载估算为 20 GiB 显存和 32 GiB 系统内存。Strata 为后续计算和桌面预留 4,608 MiB，再决定多少专家权重常驻显存。

## 准备模型目录

以下路径均相对同一个模型目录。完整部署需要约 50 GB 磁盘空间。

1. 从 [Strata 的 Qwen4 权重仓库](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata/tree/be0314cb8e869650794a139c336a62af475ec561) 下载 `Qwen4-35B-A3B-Balanced.strata`、`Qwen4-35B-A3B-PLE-Q8_0.gguf`、`Qwen4-35B-A3B-MTP.strata`、`Qwen4-35B-A3B-Vision.strata` 和 `tokenizer/`。权重和分词器分别有自己的 `SHA256SUMS.txt`。
2. 从 [Strata v0.2.29](https://github.com/Niko1221/Strata/releases/tag/v0.2.29) 下载 Windows x86_64 的 Control 0.1.78 ZIP 和 q4-lite 0.1.77 CUDA 13 压缩包。校验发布页的 SHA-256，将 Control 解压到 `runtime/`，将 CUDA 包解压到 `runtime/components/shapes/q4_lite/engine/0.1.77-cuda13/`。该目录下应直接包含 `engine-component.json` 和 `strata-q4-lite.exe`。
3. 在模型目录运行以下 PowerShell 命令，使用 Control 自带的 Python 转换分词器。将本目录的 [strata-run.json](strata-run.json) 放入模型目录。

```powershell
.\runtime\python\python.exe -c "import sys; sys.path.insert(0,'runtime/tools'); from strata_tokenizer import extract_hf; extract_hf('tokenizer','pack',pre='qwen35')"
```

## 通过网关调用

将 [config.windows.json](config.windows.json) 的 target 和 profile 合并到网关配置中，把 `cwd` 设为模型目录。将其 `exposed_models` 条目追加到要使用的 `api_interfaces` 接口。运行中的网关通过 Admin 的 **Save & Reload** 应用配置。

使用此 Windows 配置启动网关时，`--privacy-mode` 支持 Cherry Studio 的 OpenAI 兼容聊天、流式回复和工具调用。模型 ID 与普通模式相同，首个请求需要等待权重加载。隐私启动使用随网关发布的文本配置、部署目录内的 Control 0.1.78 和 CUDA q4-lite 0.1.77。网关验证回环连接的进程归属，Control 通过管道与引擎交换会话数据。当前 Strata 视觉引擎使用图片临时文件，因此隐私模式下带图请求返回 HTTP 409。

OpenAI 和 Anthropic 客户端均使用模型 ID `qwen4-35b-a3b`，分别调用 `/v1/chat/completions` 和 `/v1/messages`。Playground 使用同一接口的访问密钥。下面的 PowerShell 示例从环境变量 `FAKE_OLLAMA_API_TOKEN` 读取已有 API 密钥。

```powershell
$body = @{
    model = 'qwen4-35b-a3b'
    messages = @(@{ role = 'user'; content = '请用一句话介绍月球。' })
    max_tokens = 256
} | ConvertTo-Json -Depth 4
$headers = @{ Authorization = "Bearer $env:FAKE_OLLAMA_API_TOKEN" }
$reply = Invoke-RestMethod 'http://127.0.0.1:21435/v1/chat/completions' -Headers $headers -Method Post -ContentType 'application/json; charset=utf-8' -Body ([Text.Encoding]::UTF8.GetBytes($body))
$reply.choices[0].message.content
```
