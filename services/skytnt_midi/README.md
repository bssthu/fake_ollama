# SkyTNT MIDI 作曲

Playground 连接 API 后选择「MIDI 作曲 / 续写」，再选模型。三个模型共用同一份 tv2o-medium 权重，每个模型有独立的按需启动进程。东方和 J-pop 进程启动时合并各自的官方 LoRA，空闲五分钟释放。

| 模型 ID | 风格 |
|---|---|
| `skytnt-midi-base` | 通用预训练版 |
| `skytnt-midi-touhou` | 东方 LoRA |
| `skytnt-midi-jpop` | J-pop LoRA |

## API

向 API 监听的 `POST /v1/midi/generations` 发送 JSON，使用该监听的凭据。乐器列表使用从 0 开始的 General MIDI 编号。速度、乐器、拍号和调号是起始音乐事件，模型在续写中可以发展或改变它们。

```powershell
$headers = @{ Authorization = "Bearer $env:FAKE_OLLAMA_API_KEY" }
$url = 'http://127.0.0.1:21435/v1/midi/generations'
$payload = @{model='skytnt-midi-touhou'; instruments=@(73,46,48); drum_kit=0; bpm=160; meter='4/4'; key='Dm'; events=256; seed=42}
$song = Invoke-RestMethod -Method Post -Uri $url -Headers $headers -ContentType application/json -Body ($payload | ConvertTo-Json)
[IO.File]::WriteAllBytes("$PWD/song.mid", [Convert]::FromBase64String($song.midi_base64))
```

续写时发送 `midi_base64`（标准 MIDI 0/1，最多 256 KiB），用 `prefix_events` 选择开头 1–2047 个有效事件，默认取前 512 个。文件提供配器和速度。返回的 MIDI 包含经过分词器整理的前缀及新生成的部分。`events` 控制新增事件上限（8–2048），实际播放时间由乐曲决定。`seed` 可复用，`temperature` 可设为 0.2–1.5。返回种子、生成事件数、前缀事件数及整曲时长。需要试听时传 `preview: true`，返回 `preview_wav_base64`，使用 GM SoundFont 渲染最多 30 秒。

## Windows 部署

模型根目录默认为 `J:\Projects\LLM_Models\SkyTNT-MIDI`。从该目录运行以下命令安装对应版本。Python 3.13、NVIDIA CUDA 13 版 PyTorch 及适配驱动用于此配置。

```powershell
git clone --branch v1.3.5 --depth 1 https://github.com/SkyTNT/midi-model.git runtime
uv venv .venv --python 3.13
uv pip install --python .venv/Scripts/python.exe torch==2.9.1+cu130 --index-url https://download.pytorch.org/whl/cu130
uv pip install --python .venv/Scripts/python.exe transformers==4.48.3 peft==0.14.0 numpy Pillow mido pydantic pyfluidsynth
hf download skytnt/midi-model-tv2o-medium config.json generation_config.json model.safetensors --revision 0f8f265d4330f4e46527ac2313200254c5757f5f --local-dir base
hf download skytnt/midi-model-tv2om-touhou-lora adapter_model.safetensors adapter_config.json --revision 13bc5efd8b0049a094ad3a0faed7d78a86d73c33 --local-dir touhou
hf download skytnt/midi-model-tv2om-jpop-lora adapter_model.safetensors adapter_config.json --revision c1559e14b2af03c59c49be31e8da1a9f6d428fb9 --local-dir jpop
hf download skytnt/midi-model soundfont.sf2 --local-dir .
```

将 FluidSynth 2.6.3 的 Windows x64 压缩包解压到模型目录下的 `fluidsynth/`，保留 DLL 及其依赖。将配置示例中的 targets 和 profiles 追加到网关配置，并将三个模型加入要开放的 API 监听的 `exposed_models`。按本机项目路径调整启动命令，重启网关后即可使用。[配置示例](config.windows.json) · [上游推理代码](https://github.com/SkyTNT/midi-model/tree/v1.3.5) · [FluidSynth 发布包](https://github.com/FluidSynth/fluidsynth/releases/tag/v2.6.3)
