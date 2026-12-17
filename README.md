# 修图工作台 · RetouchWorkbench

面向活动摄影师与日常批量出片的**本地离线 AI 选片与 Lightroom 级自动精修工作台**。采用「引用原片」模式，不复制、不移动磁盘原片，所有修图参数、选片记录与个人审美自学习数据均留存本机 SQLite，成片另存输出。

## 核心特性

- **原片零搬运**：直接读取本机文件夹（支持自动配对同目录同名 JPG + RAW），原片纹丝不动；支持从侧栏一键移除已修完的活动记录（保留原片、成片与已学审美习惯）。
- **智能选片与按人保底**：
  - 自动区分「单人特写 / 会场全景 / 观众席全景 / 多人合影」，过滤背景虚化脸与贴边残脸；
  - 结合同人相对睁眼基准、口型自然度、低头姿态与演讲手势综合排序，每个主讲人与每类全景均提供主推与同组备选；
  - 可选接入 OpenAI 兼容视觉大模型（Gemini / Qwen-VL / Ollama 等）仅对筛选后的 Top 候选做语义复核，默认完全离线。
- **Lightroom 级自动初修与审片台**：
  - `process=3` 线性光分块调色管线，大屏逆光优先提亮前景人脸至通透区间并保护高光与肤色；
  - 双轴水平/垂直透视与水平线自动矫正（保护边缘人脸与大屏标题），支持 3:2 / 16:9 / 自由交互裁剪与保守 3:2 智能裁剪建议；
  - 滑块右侧可直接键入数值，拖动期间实时低延迟预览、松手补高清定帧；自带零额外请求实时 RGB 直方图、溢出提示、`Ctrl+Z`/`Ctrl+Y` 历史栈与勾选式局部复制/粘贴；
  - 同场景后台同步（按同批次同环节时间窗口保留各自测光与构图差异）。
- **最高画质导出**：默认「原尺寸最高画质 (Q100 · 4:4:4 全色度 + 霍夫曼优化)」，可选 1920px / 1280px 规格，支持保留并继承配对 JPG 的相机 EXIF。
- **本机个人审美自学习**：
  - 按 6 大场景（报告厅大屏 / 教室听课座谈 / 人物合影 / 室外日光 / 暗背景舞台 / 一般室内）在定稿时平滑学习调色偏移，同时以有界成对排序学习选片口味；
  - 支持只读导入 Lightroom 历史成片内嵌 `crs:*` XMP 一键冷启动，支持透明查看、版本回退与按场景重置。

## 快速开始（Windows 10/11 x64）

仓库已包含预编译前端静态资源 `frontend/dist/`，**普通用户无需安装 Node.js** 即可直接运行：

1. **克隆仓库**
   ```powershell
   git clone https://github.com/Passen/RetouchWorkbench.git
   cd RetouchWorkbench
   ```
2. **一键初始化环境与模型**（推荐预先安装 [uv](https://docs.astral.sh/uv/) 或 Python 3.11）
   ```powershell
   .\setup.bat
   ```
   > 脚本优先使用 uv，也可使用 Python 3.11 x64。它创建 `backend\.venv`，安装依赖，并从 [InsightFace 发布包](https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip) 提取 `det_10g.onnx`、`w600k_r50.onnx` 和 `2d106det.onnx`。默认只安装这三个核心模型。
3. **启动修图工作台**
   - 双击 `start.bat`，浏览器自动打开 `http://127.0.0.1:8765`。
   - 如需自定义端口，可设置环境变量 `RETOUCH_PORT`（例如 `set RETOUCH_PORT=8800`）。

首次启动会生成 `config.json`。也可用 `RETOUCH_CONFIG` 指向独立配置文件。工作目录和模型目录请使用本机绝对路径。服务仅监听本机，`start.bat --no-browser` 可关闭自动打开浏览器的行为。

### 离线安装和可选模型

可将上面的 ZIP 拷到本机后执行以下命令，或直接将三个文件放入 `models\buffalo_l\`。也可用 `--url` 指定可信的 HTTPS 镜像。

```powershell
.\backend\.venv\Scripts\python.exe scripts\download_models.py --archive .\buffalo_l.zip
.\backend\.venv\Scripts\python.exe scripts\download_models.py --check
```

- `--check` 仅检查文件是否存在、大小和格式标记，不联网、不写文件。退出码 0 表示完成检查，请阅读输出中的缺失项。
- `--models-dir` 指定安装目录，需将配置的 `models_dir` 设为同一目录。加 `--with-optional` 可联网补装 MODNet 人像分离与 OpenCV YuNet/SFace 回退模型。
- 缺模型时仍可打开工作台、浏览和手工调整。补齐模型后重启，再次打开原片文件夹即可补识别。会保留已保存的手工调整。

## 目录结构

```text
RetouchWorkbench/
├── backend/
│   ├── app/                  # FastAPI 后端（选片、调色、透视、自学习、导出）
│   ├── scripts/              # 千张图库离线性能基准脚本
│   ├── tests/                # pytest 自动化测试
│   └── pyproject.toml
├── frontend/
│   ├── src/                  # React + TypeScript + Tailwind 前端源码
│   ├── dist/                 # 预编译静态产物（克隆即可免装 Node 运行）
│   └── tests/                # Playwright 端到端浏览器测试
├── scripts/
│   └── download_models.py    # ONNX 模型按需下载与检查脚本
├── config.example.json       # 示例配置（首次启动自动生成本机 config.json）
├── setup.bat                 # Windows 一键安装脚本
├── start.bat                 # 启动服务（默认 8765 端口）
└── LICENSE                   # MIT License
```

## 开发与测试

```powershell
# 1. 运行后端测试
Set-Location backend
.\.venv\Scripts\python.exe -m pytest -v

# 2. 检查模型就绪状态
Set-Location ..
.\backend\.venv\Scripts\python.exe scripts\download_models.py --check

# 3. 修改前端源码后重新构建 frontend/dist
Set-Location frontend
npm ci
npx tsc --noEmit
npm run build

# 4. 运行 Playwright 端到端测试（需系统 Chrome 与 Playwright）
npm install --no-save playwright
$env:CHROME_PATH = "$env:ProgramFiles\Google\Chrome\Application\chrome.exe"
node tests/develop.cjs
node tests/taste.cjs

# 5. 合成千张照片性能基准
Set-Location ..
.\backend\.venv\Scripts\python.exe backend\scripts\benchmark_scale.py
```

## 隐私与安全说明

- `config.json`（含可选 VLM API Key）、`library_data/`（本机 SQLite 与缩略图缓存）和 `models/` 均已在 `.gitignore` 中排除。
- 原片仅只读访问。启用外部视觉模型后，候选图片的缩小版本会发给指定服务商，请确认照片可外发。API 密钥保存在本机配置文件中，设置接口仅回传掩码。更换模型服务地址后请重新输入密钥。
- 测试使用临时库。可通过 `PYTHON_BIN` 指定浏览器测试的 Python 解释器，`RETOUCH_TEST_MODELS` 指定 pytest 读取的本机模型目录。无模型时会跳过依赖权重的就绪检查。

## License

本仓库代码采用 [MIT License](LICENSE) © 2026 Passen。模型权重不随代码分发，使用前请核对各项目的模型许可及用途限制，包括 [InsightFace](https://github.com/deepinsight/insightface)、[MODNet](https://github.com/ZHKKKe/MODNet) 和 [OpenCV Zoo](https://github.com/opencv/opencv_zoo)。字体另见 [Inter 许可](frontend/public/fonts/Inter-LICENSE.txt)。
