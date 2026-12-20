# TRU-FACT Pre-alignment v0.1.0

[English](README.md) · 简体中文

本仓库配套 TRU-FACT 论文，用于把一层 in-vivo 显微图像配准到一层或多层 ex-vivo 图像，并借助 SomaPrint 检查候选细胞配对。

**[下载完整 ZIP，包含源码、桌面 GUI 脚本和三组样例](https://github.com/ZhengjiZhang/TRUFACT-Prealignment-Paper/releases/download/v0.1.0/TRUFACT-Prealignment-Paper-v0.1.0.zip)**

[简明安装说明](Read_Me_To_Start_1min.txt) · [完整操作手册](desktop/README.md) · [方法与参数](docs/PAPER_METHOD.md) · [论文示例复现及验证范围](docs/PAPER_VALIDATION.md)

## 首次启动

本版在 **Windows x64 和 64 位 Python 3.11** 上测试。请先安装 Python，首次配置需要联网，建议至少预留 **10 GB** 加上数据和结果所需空间。本次发布提供 Python 源码，界面库和计算依赖在本机安装。

1. 将整个 ZIP 解压到可写的短路径。在包含 `TRUFACT_GUI.py` 的文件夹中打开 PowerShell。
2. 依次运行以下两条命令，为图形界面安装独立环境。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-gui.txt
```

3. 运行下方命令启动界面。以后再次打开时只需运行这一条。

```powershell
.\.venv\Scripts\python.exe TRUFACT_GUI.py
```

4. 计算环境可选 **Install Recommended Environment** 自动安装。已有兼容环境时，选 **Use an Existing Environment** 并检查其 Python 解释器。支持 CPU，也可以用兼容的 GPU 加速。
5. 在 **Settings → Inputs** 打开下表第一组的两张图，保持 **Auto-detect scale** 开启，in-vivo 像素尺寸使用 **1.31 µm/px**。两侧均保持 **Specify cell diameter** 未勾选，点击 **Run**。

若系统找不到 `py`，可将 `py -3.11` 换成 Python 3.11 解释器的路径。详细步骤见[安装与故障排查](desktop/README.md)，命令行用法见[开发者说明](docs/DEVELOPMENT.md)。

## 三组样例

首次选择文件时默认打开 `desktop/src/trufact_desktop/example_data`。界面层号从 1 开始，每次运行只选一层 in-vivo。两侧文件应来自同一文件夹。

| 练习 | In-vivo | Ex-vivo |
|---|---|---|
| M1 单层对单层 | `in_vivo_M1_2P.tif` | `ex_vivo_M1_2P.tif` |
| 单层对多层 | `02_one_plane_to_stack` 中的 `in_vivo_single_plane.tif` | `ex_vivo_zstack_22_planes.tif`，先试第 11–13 层 |
| 多层对多层 | `03_stack_to_stack_Dataset2` 中的 `in_vivo_Dataset2_zstack.tif` 第 33 层，或 `in_vivo_Dataset2_z033.tif` 第 1 层 | `ex_vivo_Dataset2_zstack.tif`，先试第 26–30 层 |

直接克隆仓库或下载 GitHub 自动生成的 **Source code** 仅包含第一组样例图像。需要两组 z-stack 或复现图 C–F 时，可下载上方完整包，也可[单独添加样例](docs/DEVELOPMENT.md#optional-larger-example-inputs)。

## 检查与保存结果

- 先在 **Images** 检查分割，再在 **Alignment** 检查叠加图。点击细胞后，可在 **Cell matches** 跟踪同一配对。使用 z-stack 时，再检查 **Across planes** 中相邻层的一致性。
- **Supported** 是自动评估结果，仍可能出现假阳性或假阴性。用于最终分析前，请根据实际数据核对分割、配准、标定和细胞配对。
- **Export** 可保存逐层与逐对 CSV、JSON。JSON 区分选中的候选变换和精修后的变换。**Save image…** 面向当前平面对，**Save all images…** 覆盖已分析的平面。保存 `.trufact` 文件可重新打开结果。
- 建议保留两侧原图、实际使用的标签图和运行设置。重新分割可能改变结果。参照[图 C–F 的复现步骤](docs/PAPER_VALIDATION.md)，可直接用所附标签在 CPU 上运行。

本项目中的细胞匹配实现改编自课题组的 [Soma-print 项目](https://github.com/schnitzer-lab/Soma-print_v1.34)。[实现说明](somaprint/README_devnotes.md)

[发布页面](https://github.com/ZhengjiZhang/TRUFACT-Prealignment-Paper/releases/tag/v0.1.0) · [更新记录](CHANGELOG.md) · [联系 Zhengji Zhang](mailto:zhjzhang@stanford.edu)
