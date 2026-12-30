# 海光 HCU 联编 vLLM 0.36.0 和 Rust 前端

在 Adapter 仓库根目录执行以下命令。`--with-vllm` 先构建 vLLM，
验证随包的 `vllm-rs`、原生扩展和设备架构，再构建互锁的
`sgl-kernel` 与 `hcu-adapter`。三个 wheel 各自安装，不嵌套打包。
Plugin 单独构建。省略联编参数时保持原来的双包构建。

## 1. 检查编译环境

示例使用 Python 3.12、带 HIP 的海光 PyTorch 2.13、DTK 26.10 和 AI LLVM 22。
需要 Git、CMake、Ninja、C/C++ 编译器、Make、Perl、pkg-config、rustup 和
匹配的 vLLM 运行依赖。使用全新工作目录，避免把旧 wheel 当成本次产物。
先确认五个架构都能由本机编译器处理。旧版编译器可能不识别 gfx946。

```bash
source /opt/dtk/env.sh
export ROCM_PATH=/opt/dtk
/opt/dtk/aillvm/bin/clang++ --version
c++ -print-file-name=librocm_smi64.so
unset PYTHONPATH
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
export PYTHON="$VIRTUAL_ENV/bin/python"
python -m pip show wheel >/dev/null || python -m pip install --no-deps "wheel==0.45.1"
python -m pip show setuptools-scm >/dev/null || python -m pip install --no-deps setuptools-scm
python -m pip show setuptools-rust >/dev/null || python -m pip install --no-deps setuptools-rust
python -m pip show ninja >/dev/null || python -m pip install --no-deps ninja
python -m pip show auditwheel >/dev/null || python -m pip install auditwheel patchelf
python -c 'import torch; print(torch.__version__, torch.version.hip); assert torch.version.hip'
cmake --version
ninja --version
```

在 DTK 26.10 镜像中，确认上面的 C++ 命令返回库文件路径，例如
`/opt/hyhal/lib/librocm_smi64.so`。若它只返回文件名，先核实镜像的
HyHAL 开发包和 DTK 环境初始化。链接器通过 `LIBRARY_PATH` 找库，
编译器通过 `CPLUS_INCLUDE_PATH` 找头文件。只设置运行时动态库路径仍可能链接失败。

## 2. 准备 Rust 和编译参数

首次联编需要下载锁文件中的 Cargo 依赖。离线节点需提前准备相同工具链、
Cargo 缓存或 vendor 源，以及 CMake 所需的依赖。根据主机内存调整并发数。

```bash
rustup toolchain install 1.95.0 --profile minimal
export RUSTUP_TOOLCHAIN=1.95.0
rustc --version
cargo --version
export DAS_DTK_TAG=2610
export AMDGPU_TARGETS='gfx928;gfx92a;gfx936;gfx938;gfx946'
export MAX_JOBS=16
export CARGO_BUILD_JOBS=8
```

联编脚本还支持用 `VLLM_AMDGPU_TARGETS` 只覆盖 vLLM 的架构列表（默认沿用
`AMDGPU_TARGETS`）。在 CI 等同时构建 sgl-kernel 的场景，可用它让 vLLM 固定为上述
五个架构，而 sgl-kernel 继续使用 `AMDGPU_TARGETS` 的完整列表。

## 3. 选择一种源码获取方式

**联网构建** 只从 [vllm-project/vllm](https://github.com/vllm-project/vllm)
拉取官方 tag。构建不需要访问 OpenDAS 或配置其凭据。脚本在临时目录校验
[line card](../../ci/line_card.json) 的提交，应用随 Adapter 发布的
[hcu.patch](hcu.patch)，按 [hcu.lock.json](hcu.lock.json) 校验补丁 SHA-256
和完整 Git tree。任何一项不匹配都会在启动 Cargo 和 CMake 前停止。
使用无发布凭据的独立构建环境，AI LLVM 目录需有唯一一份 HIP 运行时包装头文件。

```bash
bash packaging/build.sh --with-vllm
```

**本地镜像构建** 已有包含官方提交的本地 Git 仓库时，跳过下面两行。

```bash
git init ../vllm-mirror
git -C ../vllm-mirror fetch --depth=1 https://github.com/vllm-project/vllm.git refs/tags/v0.36.0:refs/tags/v0.36.0
```

将整个镜像目录连同隐藏的 `.git` 复制到编译节点，确认官方提交可读。只使用镜像中的提交对象，不读取其未提交改动。

```bash
git -C ../vllm-mirror cat-file -t 770a0d5eab903ce8c34f7fd24334cb190dabae94
python third_party/vllm/build.py --check-source --mirror "$PWD/../vllm-mirror"
bash packaging/build.sh --with-vllm --vllm-mirror="$PWD/../vllm-mirror"
```

vLLM 构建先产出带戳的 `linux_x86_64` wheel。manylinux 修复是独立的系统相关步骤：
在 glibc 2.28 的 Rocky 8 DTK 容器里 `source /opt/dtk/env.sh` 后运行
`bash third_party/vllm/repair_manylinux.sh dist/vllm-*.whl`，生成
`dist/vllm-0.36.0+dtk2610.torch2130.<stamp>-cp312-cp312-manylinux_2_28_x86_64.whl`
并移除原始 wheel。排除项复用 torch HCU wheel 的 reviewed manylinux 清单。

从无 Git 元数据的 Adapter 源码归档构建时，在构建命令末尾加 `--no-stamp`。
此参数去掉 Adapter、配套内核和 vLLM wheel 的时间与提交后缀；Rust 前端与 vLLM
共用 DTK 和 PyTorch 版本标签。

没有 GitHub Actions 时，在已按 workflow 安装好 DTK、torch 和 AICC 的 Linux 容器、仓库根目录，
先生成并导出外部 `DAS_BUILD_STAMP`，再运行
`bash third_party/vllm/build_wheel.sh`（`VLLM_AMDGPU_TARGETS` 可覆盖，默认五个
hcu.patch 支持的架构）。脚本从 `/opt/dtk/.info/rocm_version` 探测 DTK 版本、从当前
Python 导入 torch 探测 torch 版本并检查 AICC，不安装 DTK/torch/AICC，也不生成
`DAS_BUILD_STAMP`；它安装 Rust 1.95.0 和构建依赖，
配置 rsproxy-sparse Cargo 源并调用 `third_party/vllm/build.py` 产出 raw vLLM
wheel，不构建 adapter/sgl-kernel，也不做系统相关的 manylinux 修复。
Rocky 8 上脚本发现缺少 Perl 模块时会自动安装 `perl-core`/`perl-Time-Piece`；
随后按上面的 `repair_manylinux.sh` 步骤单独修复 manylinux。可用 `VLLM_MIRROR`
指定本地 vLLM 源码镜像。

## 4. 验证产物并安装

以下命令假设同级目录已有 [vllm-plugin-das](https://github.com/HYGON-AI/vllm-plugin-das)
的配套源码。在刚创建的虚拟环境中操作。先让 pip 根据四个 wheel 的
`Requires-Dist` 离线检查当前镜像，检查过程不下载、不安装任何包。

```bash
python tools/vllm_wheel_targets.py --targets "$AMDGPU_TARGETS" dist/vllm-*.whl dist/sgl_kernel-*.whl
python -m pip wheel --no-deps --no-build-isolation ../vllm-plugin-das/adapter_extension -w dist
sha256sum dist/*.whl
python -m pip install --dry-run --no-index dist/*.whl
```

**检查成功就跳过补包步骤。** 保留镜像中现有的包。若检查报错，先确认包是否存在。
例如旧版 0.33 镜像缺少 `meteorjson` 时，服务会在导入 API 路由时失败。
以下命令仅在缺包时从已配置的软件源安装到虚拟环境，不改动其他包。
离线时在 `pip install` 后加 `--no-index --find-links=/path/to/wheelhouse`。

```bash
python -m pip show meteorjson >/dev/null || python -m pip install --no-deps "meteorjson>=3.13.0,<4"
python -m pip install --dry-run --no-index dist/*.whl
```

已有包版本冲突与缺包分开处理。例如 0.36.0 要求 `xgrammar==0.2.9`、
`compressed-tensors==0.20.1` 和 OpenTelemetry API、SDK、OTLP exporter
`>=1.45.1`。main 镜像按 line card 目标版本以 `--no-deps` 安装 vLLM 本体，
`hcu-adapter[vllm-runtime]` extra 只承载其运行依赖。遇到版本冲突时记录差异，
使用已匹配的环境验证，不自动升级镜像。
保留配套的海光 PyTorch 和 Triton。运行依赖检查通过后，
只在新虚拟环境安装本次四个产物。即使镜像已有同版本号的旧构建，也能验证实际导入路径。

```bash
python -m pip install --no-index --no-deps --ignore-installed dist/*.whl
cd ..
python -c 'import pathlib, sys, vllm; print(vllm.__file__); assert pathlib.Path(vllm.__file__).resolve().is_relative_to(sys.prefix)'
vllm --version
vllm serve --help
python -c 'import pathlib, subprocess, vllm; subprocess.run([pathlib.Path(vllm.__file__).with_name("vllm-rs"), "--version"], check=True)'
```

确认导入路径属于新环境。在空闲 HCU 上核对 BF16 结果。

```bash
python - <<'PY'
import torch
import vllm._C
print(vllm._C.__file__)
x = torch.randn(32, 4096, dtype=torch.bfloat16, device="cuda")
w = torch.randn(4096, dtype=x.dtype, device=x.device)
out = torch.empty_like(x)
torch.ops._C.rms_norm(out, x, w, 1e-6)
ref = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)
torch.testing.assert_close(out, (ref * w.float()).to(x.dtype))
print("rms_norm PASS")
PY
```

## 5. 用 Rust 前端发送一次真实请求

按挂载路径替换模型。第一个终端启动服务。

```bash
VLLM_USE_RUST_FRONTEND=1 vllm serve /models/Qwen3-8B --served-model-name smoke --host 127.0.0.1
```

第二个终端等待健康检查通过，再确认返回内容。完成后在第一个终端按 Ctrl+C 退出。

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"smoke","messages":[{"role":"user","content":"只回答数字，1+1 等于几？"}],"temperature":0,"max_tokens":128,"chat_template_kwargs":{"enable_thinking":false}}'
```

## 升级与 CI

仅运行 L1.5 上游测试时需要 `tblib`。镜像中缺少它时执行
`python -m pip show tblib >/dev/null || python -m pip install --no-deps tblib`。
正常服务不需要额外安装该测试依赖。

补丁的初始来源为 OpenDAS 提交 `81aafaab7aba123375a6f265da6d44631377726d`
中的七个构建和运行文件。已去掉未使用的汇编宏、旧版安装文档和独立测试脚本。
只保留 DTK 编译、原生扩展、依赖声明和 HIP 运行库发现相关改动。

升级时先对照官方实现删除已被上游覆盖的差异。在干净的官方 tag 上审查剩余
改动，用 `git add` 暂存目标文件，在 vLLM 工作目录执行以下命令。
确认新增文件也已暂存。将输出的补丁摘要、源码树和官方提交写入
`hcu.lock.json`，同步更新 line card。切勿在验证失败后自动刷新锁文件。

```bash
git diff --cached --check
git -c diff.suppressBlankEmpty=true diff --cached --binary --full-index --no-ext-diff --no-textconv > ../adapter-das/third_party/vllm/hcu.patch
sha256sum ../adapter-das/third_party/vllm/hcu.patch
git write-tree
git rev-parse HEAD
```

返回 Adapter 根目录。第一步只跑离线 CPU 单测，第二步从官方拉取并验证实际
源码，无需安装 DTK、Torch 或 Rust。设备测试单独记录架构、Rust 版本、扩展数值及服务请求。

```bash
python -m pytest -q tests/adapter/test_ci_vllm_third_party.py tests/adapter/test_ci_vllm_wheel_targets.py
python third_party/vllm/build.py --check-source
```
