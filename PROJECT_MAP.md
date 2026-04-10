# MinerU Project Map

## 1. 项目概览 (Project Overview)
MinerU 是一个高性能的智能文档提取工具，旨在将 PDF 文档（包括扫描件和电子版）转化为机器可读的格式（如 Markdown, JSON）。它特别针对科技文献中的公式、表格和图表进行了优化。

## 2. 目录结构映射 (Directory Structure Mapping)

```text
i:\MinerU
├── .github/                # CI/CD 配置
├── demo/                   # 演示脚本与示例文件
├── docker/                 # Docker 构建文件 (支持 CUDA, NPU, MPS 等)
├── docs/                   # 项目文档 (用户手册, FAQ)
├── mineru/                 # [核心代码库]
│   ├── backend/            # 后端核心逻辑
│   │   ├── hybrid/         # [Hybrid Backend] VLM + Pipeline 混合模式 (默认推荐)
│   │   │   └── hybrid_analyze.py  # 混合模式主入口
│   │   ├── pipeline/       # [Pipeline Backend] 传统深度学习流水线
│   │   │   ├── pipeline_analyze.py # 流水线模式主入口
│   │   │   └── batch_analyze.py    # 批量推理控制器
│   │   └── vlm/            # [VLM Backend] 纯视觉大模型后端
│   ├── cli/                # 命令行与 API 接口
│   │   ├── client.py       # CLI 入口 (mineru 命令)
│   │   ├── fast_api.py     # HTTP API 服务
│   │   └── models_download.py # 模型下载工具
│   ├── data/               # 数据 IO 与格式定义
│   ├── model/              # 原子模型封装
│   │   ├── layout/         # 布局分析 (DocLayoutYOLO)
│   │   ├── mfd/            # 公式检测 (YOLOv8)
│   │   ├── mfr/            # 公式识别 (UniMerNet)
│   │   ├── ocr/            # 光学字符识别 (PaddleOCR)
│   │   └── table/          # 表格结构识别
│   └── utils/              # 通用工具 (PDF 处理, 图像处理, 配置加载)
├── projects/               # 子项目 (MCP, Tianshu 等)
├── tests/                  # 测试用例
├── requirements.txt        # 依赖列表
└── pyproject.toml          # 项目构建配置
```

## 3. 核心功能流向 (Core Data Flow)

### 3.1 入口层 (Entry Layer)
- **CLI**: 用户通过 `mineru` 命令触发，由 `mineru/cli/client.py` 解析参数。
- **API**: 通过 `mineru/cli/fast_api.py` 接收 HTTP 请求。
- **分发**: `mineru/cli/common.py` 中的 `do_parse` 函数根据配置分发到不同的 Backend。

### 3.2 逻辑层 (Logic Layer)

#### Hybrid Mode (Default)
> 结合 LLM 的语义理解与专用模型的精度。
- **Controller**: `mineru/backend/hybrid/hybrid_analyze.py`
- **Flow**:
    1. **VLM Inference**: 使用 VLM 模型提取文档整体结构和文本。
    2. **Refinement**: 针对 VLM 输出中的公式、表格区域，调用 `Pipeline` 中的原子模型进行二次识别。
    3. **Merge**: 将 VLM 的宏观结构与原子模型的微观细节合并。

#### Pipeline Mode
> 纯传统的计算机视觉流水线。
- **Controller**: `mineru/backend/pipeline/pipeline_analyze.py`
- **Flow**:
    1. **Rasterization**: PDF -> Images (`mineru/utils/pdf_image_tools.py`)
    2. **Layout Analysis**: 识别版面元素 (`DocLayoutYOLO`)。
    3. **Component Extraction**:
        - **Formula**: MFD (Detect) -> MFR (Recognize)。
        - **Table**: Table Cls -> Structure Rec -> Cell OCR。
        - **Text**: OCR。
    4. **Assembly**: 根据几何坐标重组 Markdown。

### 3.3 模型层 (Model Layer)
- **管理**: `AtomModelSingleton` (单例) 负责加载和缓存模型。
- **原子能力**:
    - **Layout**: `DocLayoutYOLO`
    - **Formula**: `YOLOv8` + `UniMerNet`
    - **OCR**: `PaddleOCR`
    - **Table**: `StrucTexT` / `TableMaster`

## 4. 关键开发维护点 (Development & Maintenance)

- **新增模型**: 在 `mineru/model/` 添加实现，并在 `mineru/backend/pipeline/model_init.py` 注册。
- **调整后处理**: 修改 `*_mkcontent.py` 文件来调整 Markdown 生成逻辑。
- **模型下载**: 维护 `mineru/cli/models_download.py` 中的模型 URL 和版本。
