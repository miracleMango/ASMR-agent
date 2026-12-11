# CosyVoice2 耳语服务

GPU 服务器加载 CosyVoice2-0.5B 和参考音色，通过本机回环地址提供 HTTP 服务。Windows 工作站通过 SSH 隧道请求合成，并完成后处理、时长统计和试听文件导出。

## 1. 上传代码

在 Windows PowerShell 的项目根目录运行。把前三行替换为 GPU 服务器实际的 SSH 账号、主机名和端口。如果服务器已有包含 T4 文件的项目副本，可直接进入下一节。

```powershell
$sshTarget = "your-user@gpu-host"
$sshPort = 22
$remoteDir = "asmr-tts"
ssh -p $sshPort $sshTarget "mkdir -p $remoteDir/services/tts_server"
scp -P $sshPort -r asmr_agent config.yaml "${sshTarget}:${remoteDir}/"
$ttsFiles = "app.py", "engine.py", "voices.py", "requirements.txt", "voices.example.yaml"
foreach ($file in $ttsFiles) {
    scp -P $sshPort (Join-Path "services/tts_server" $file) "${sshTarget}:${remoteDir}/services/tts_server/"
}
ssh -p $sshPort $sshTarget
```

## 2. 安装 GPU 端依赖和权重

下面的命令用于 Linux GPU 实例。先确认驱动、GPU 和 Python 3.11。这里固定使用上游的 CUDA 12.1 依赖组合，按实际实例核对驱动及显卡支持后安装。Ubuntu/Debian 如缺少系统工具，可运行 `sudo apt-get install git build-essential sox libsox-dev ffmpeg`，并使用平台提供的 Python 3.11 和 venv 支持。已有项目虚拟环境时，沿用该目录下的 `.venv`。

```bash
cd ~/asmr-tts
nvidia-smi
python3.11 --version
python3.11 -m venv .venv

git clone https://github.com/QwenAudio/CosyVoice.git services/tts_server/CosyVoice
revision=$(.venv/bin/python -c 'import re; from pathlib import Path; print(re.search(r"(?m)^\s+upstream_revision: ([0-9a-f]+)$", Path("config.yaml").read_text(encoding="utf-8"))[1])')
git -C services/tts_server/CosyVoice checkout --detach "$revision"
git -C services/tts_server/CosyVoice submodule update --init --recursive
.venv/bin/python -m pip install -r services/tts_server/CosyVoice/requirements.txt -r services/tts_server/requirements.txt
.venv/bin/python -c "import torch, torchaudio; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name())"

.venv/bin/python - <<'PY'
from pathlib import Path
from huggingface_hub import snapshot_download
from asmr_agent.config import load_config

settings = load_config()["whisper"]["server"]
model_dir = Path("services") / "tts_server" / settings["model_path"]
snapshot_download(settings["model_repo"], revision=settings["model_revision"], local_dir=model_dir)
PY
```

依赖和模型使用方式可核对所固定的上游提交。[CosyVoice 安装文档](https://github.com/QwenAudio/CosyVoice/tree/ace7c47f41bbd303aa6bf1ea80e6f9fbd595cd40#install) · [CosyVoice2-0.5B 模型仓库](https://huggingface.co/FunAudioLLM/CosyVoice2-0.5B)

## 3. 配置参考音色并启动

拿到录制人同意书后，将 10–20 秒的单声道中文耳语干声上传到服务端。给每份 WAV 配上准确的逐字稿。CosyVoice2 的参考音频加载器要求 WAV 采样率至少为 16 kHz。可先在 Linux 上运行 `mkdir -p services/tts_server/references`，再在 Windows 上通过 `scp -P $sshPort $referenceWav "${sshTarget}:${remoteDir}/services/tts_server/references/"` 上传。这里 `$referenceWav` 是你确认过的本地 WAV 路径。[CosyVoice 参考音频加载器](https://github.com/QwenAudio/CosyVoice/blob/ace7c47f41bbd303aa6bf1ea80e6f9fbd595cd40/cosyvoice/utils/file_utils.py#L40-L46)

```bash
cp -n services/tts_server/voices.example.yaml services/tts_server/voices.yaml
nano services/tts_server/voices.yaml

umask 077
touch .env
chmod 600 .env
nano .env
.venv/bin/python -m services.tts_server.app
```

`voices.yaml` 顶层键是乐谱所用的 `voice_id`。每项含 `ref_wav`、`ref_text` 和 `description`。相对 WAV 路径以注册表所在目录为基准。请替换示例中的文件名和逐字稿。更新参考文件或注册表后重启服务。

在服务端项目根目录的 `.env` 写入 `TTS_TOKEN=<随机生成的长令牌>`，并把同一令牌填入 Windows 项目根目录的 `.env`。真实令牌、参考录音和逐字稿留在各自机器的私有文件中。服务只监听 `127.0.0.1`，端口取自 `config.yaml`，默认 `50000`。保留启动终端，GPU 平台只需开放 SSH 入口。

## 4. 建立隧道并验收

在 Windows 的一个 PowerShell 窗口启动隧道。以下使用默认端口。如果本地端口占用，可以调整转发地址的本地端口，并同步修改 `TTS_SERVER_URL`。

```powershell
ssh -N -o ExitOnForwardFailure=yes -p $sshPort -L 127.0.0.1:50000:127.0.0.1:50000 $sshTarget
```

在另一个 PowerShell 窗口的项目根目录，将本机 `.env` 的 `TTS_SERVER_URL` 设为 `http://127.0.0.1:50000`，`WHISPER_BACKEND` 设为 `cosyvoice_http`。安装 FFmpeg 并确认 `Get-Command ffmpeg` 能找到它。

```powershell
.\.venv\Scripts\python.exe -m scripts.tts_bakeoff --health
# 把示例音色改为 /health 返回的录音音色
.\.venv\Scripts\python.exe -m scripts.tts_bakeoff --voice female_soft_01
```

`--health` 打印服务实际返回的状态、模型和音色 ID。试听脚本对五句话各跑两次，每句的两组共用参考 WAV、语速和子种子。文件写入 `runs/_tts_bakeoff/`，含单声道 48 kHz、24-bit PCM WAV、MP3 副本和 `summary_<voice_id>.md`。表格时长以处理后的 WAV 为准，耗时量的是 GPU 服务执行合成的时间，包含参考特征提取，剔除排队、传输和本机后处理。

基础组使用 `inference_zero_shot`，输入参考 WAV 和准确逐字稿。经项目负责人确认，指令组使用官方 `inference_instruct2`，复用同一参考 WAV，以指令作为模型的文本提示，并按上游设计改变语言模型的条件输入。两种方式的试听结论由项目负责人确认后记录到 `DECISIONS.md`。[CosyVoice2 指令示例](https://github.com/QwenAudio/CosyVoice/blob/ace7c47f41bbd303aa6bf1ea80e6f9fbd595cd40/example.py#L31-L58) · [指令模式的前端条件输入](https://github.com/QwenAudio/CosyVoice/blob/ace7c47f41bbd303aa6bf1ea80e6f9fbd595cd40/cosyvoice/cli/frontend.py#L157-L199)

## 接口和离线测试

两个接口都需要 `Authorization: Bearer <TTS_TOKEN>`。使用默认模式时无需额外请求头。

| 请求 | 响应 |
| --- | --- |
| `GET /health` | `{"status":"ok","model":"CosyVoice2-0.5B","voices":[…]}` |
| `POST /tts`，JSON 为 `{text, voice_id, speed, seed}` | 模型原生采样率的 `audio/wav`，响应头 `X-Synthesis-Seconds` 记录该次推理耗时 |

对比脚本用请求头 `X-TTS-Mode` 选择 `zero_shot` 或 `instruct`。两个接口都返回 `X-TTS-Version`，它包含模型版本、参考录音与逐字稿的哈希和生效的模式。客户端单次 HTTP 尝试超时 60 秒，临时故障最多额外重试三次。

Windows 项目的 `.venv` 安装 FastAPI 后，以下测试可用本地音频和测试桩执行。

```powershell
.\.venv\Scripts\python.exe -m pip install "fastapi==0.115.6"
.\.venv\Scripts\python.exe -m pytest -q tests/test_whisper_postprocess.py tests/test_whisper_http.py tests/test_tts_server.py
```
