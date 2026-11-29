# 音乐生成

`POST /v1/music/generations` 接受 JSON。响应中的 `data[0].b64_json` 为完整 FLAC 的 Base64，`duration_seconds` 为音频的实际时长，`seed` 为本次使用的种子。Playground 的“音乐生成”功能可播放并下载结果。

```json
{"model":"minimax-music-3","prompt":"Warm chamber music for an underwater palace, steady half-time pulse, soft flute and harp","lyrics":"[Intro]\n[Instrumental]\n[Interlude]\n[Outro]","duration":60,"seed":42}
```

| 参数 | ACE-Step 1.5 Turbo | MiniMax Music 3 |
|---|---|---|
| `prompt` | 必填，风格、配器、编排 | 必填，也可在文字中描述调性、速度、拍号 |
| `lyrics` | 歌词或段落标签，默认 `[Instrumental]` | 同左，长曲可写出多个段落 |
| `duration` | 目标时长，1 到 180 秒，默认 30 | 时长上限，范围相同，可提前结束 |
| `seed` | 可选 | 可选 |
| `bpm`、`timesignature`、`keyscale` | 默认 120、`"4"`、`"C major"`，拍数支持 2、3、4、6 | 通过提示词描述 |
| `reference_audio` | 可上传 PCM WAV 或 FLAC，最长 180 秒、最大 48 MiB | 仅文字输入 |

上传参考音频时用 multipart，同表单传入其余参数。ACE 会切换到音频改编工作流。下面是 PowerShell 示例，将结果写到当前目录的 `cover.flac`。

```powershell
$json = curl.exe -fsS http://127.0.0.1:21435/v1/music/generations -H "Authorization: Bearer $env:FAKE_OLLAMA_API_KEY" -F "model=ace-step-1.5" -F "prompt=Soft flute and harp" -F "duration=30" -F "reference_audio=@reference.wav"
$music = $json | ConvertFrom-Json
[IO.File]::WriteAllBytes((Join-Path $PWD 'cover.flac'), [Convert]::FromBase64String($music.data[0].b64_json))
```

## 本地部署

[配置片段](music.json)中的两个 target 共用一个按需启动的 ComfyUI 进程。两者使用相同端口、运行目录和启动命令，切换时可以回收上一模型的显存。替换 Python、ComfyUI、运行目录及 [模型路径配置](music_model_paths.yaml)的位置，将 target 与 profile 加入已有配置，并将公开模型追加到使用者所在 API 接口的 `exposed_models`。保留该接口已有的监听设置、凭据和模型。

使用含 `TextEncodeAceStepAudio1.5`、`ReferenceTimbreAudio`、`MiniMaxMusic3TextEncode` 和 `EmptyMiniMaxMusic3LatentAudio` 的 ComfyUI。本机已验证的 ComfyUI 版本为 `4a9636acd031525d37b1023af36085313b1a1543`。按模型发布目录结构放置以下权重：

- ACE 的 `checkpoints/ace_step_1.5_turbo_aio.safetensors`。[ACE-Step 1.5 权重](https://huggingface.co/Comfy-Org/ACE-Step-1.5)
- MiniMax 的 `diffusion_models/minimax_music3_dit_fp16.safetensors`、`text_encoders/minimax_music3_text_encoder_pruned_int8_convrot.safetensors`、`vae/minimax_music3_dav.safetensors`。[MiniMax Music 3 权重](https://huggingface.co/Comfy-Org/MiniMax-Music-3)
