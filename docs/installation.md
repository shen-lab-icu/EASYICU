# Install and run / 安装与启动

This page (in Chinese) covers the three ways to install EasyICU: the desktop
installer, the Python wheel for the API and browser interface (Python
3.11–3.12), and a source checkout for development. For English instructions,
see the [README](../README.md).

| 使用方式 | 需要下载 | 本机要求 |
|---|---|---|
| 桌面界面 | 对应平台的 EasyICU 安装包 | 安装包说明中的操作系统版本；自带 Python 与 Node |
| Python API / 浏览器界面 | EasyICU wheel | Python 3.11–3.12；浏览器界面需 `webapp` 依赖 |
| 开发或复现检查 | Git 源码仓库 / sdist | Python 与对应开发依赖 |

软件发行以 [GitHub Releases](https://github.com/shen-lab-icu/EASYICU/releases)
中具体版本的资产与说明为准。演示数据 Release 提供数据，不能作为应用安装包使用。

## macOS 桌面包

当前桌面构建目标为 macOS 14+ / Apple Silicon。具体经过测试的系统版本以
发行说明为准。将下列命令中的 `vX.Y.Z` 换成提供 `install_macos.sh` 的发行标签，
然后在终端运行：

```bash
curl -fsSL https://github.com/shen-lab-icu/EASYICU/releases/download/vX.Y.Z/install_macos.sh | bash
```

脚本用同一发行版本的 `SHA256SUMS.txt` 校验 DMG 的 SHA-256。安装无需 `sudo`，
优先使用 `/Applications`，没有写权限时使用 `~/Applications`。脚本只移除已安装的
`EasyICU.app` 的隔离属性，并给出打开命令。此安装方式用于未经 Developer ID
签名和公证的临床预览版。

也可打开 `.dmg`，将 `EasyICU.app` 拖入 Applications。桌面包自带运行环境。
其他平台可参阅[从源代码安装](#python-wheel)。

工作区旁的旧 `EasyICU.app` 是本机源码启动器，它通过 `project-path.txt`
定位源码；桌面构建产物则来自 `desktop/src-tauri/target/release/bundle/`。
维护者的构建与依赖更新流程见 [desktop/README.md](../desktop/README.md)。

## Python wheel

以下命令在包含 wheel 的目录中执行；将文件名替换为收到的版本：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install "./easyicu-0.1.0-py3-none-any.whl[webapp]"
python -m pip check
easyicu-webapp
```

Windows 激活命令为 `.venv\Scripts\activate`。仅使用 Python API 时可以去掉
`[webapp]`。启动后打开命令输出的本地地址；默认是 `http://127.0.0.1:8765`。
关闭终端中的服务即可停止浏览器版本。

如尚未获得 wheel，可直接从代码仓库安装，机器需有 Git：

```bash
python -m pip install "easyicu[webapp] @ git+https://github.com/shen-lab-icu/EASYICU.git"
```

该命令跟随主线开发状态；需要固定环境时，在 Git URL 后添加选定提交或标签，
并保存本次环境依赖快照。

## 首次使用

启动后选择演示数据，或连接自己有访问权限的数据目录。原始 CSV / CSV.GZ /
tar.gz 必须先完成转换；Python 提取 API 接受准备完成的数据目录。
研究流程从问题与数据源开始，审阅完整计划后执行，再查看数据、图表和证据。
外部模型功能按应用中的明确启用与配置流程使用。

个人数据、模型凭据和研究输出保存在用户自己的目录，不需加入 Git。
升级前备份研究目录和应用状态，保留此前使用的安装包与版本信息。
科学结论与临床映射状态以产品声明和对应验证证据为准。

## Source builds and verification

Build a source distribution from a clean Git checkout with `python -m build`.
The sdist includes tracked tests, fixtures, tools, and documentation through the
setuptools-scm file finder. A wheel contains the installable product resources.
Git is needed for the original source inventory, but installing an existing
wheel or sdist does not require the development checkout.

Contributors should follow [CONTRIBUTING.md](../CONTRIBUTING.md). The macOS
desktop dependency lock has its own target and does not restrict the Python
library's supported version range.
