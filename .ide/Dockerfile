# CNB 云原生开发镜像: Python 3.11 + AIOS 源码 + 依赖约束
# 依赖版本由 .ide/constraints.txt 统一掌控, 改动后镜像自动重建

FROM python:3.11-slim-bookworm

# PYTHONPATH: 指向工作区内已打补丁的 AIOS 源码目录，不再克隆未打补丁的上游仓库
# HF_*: 构建节点无法访问 HuggingFace, 权重统一走本地缓存卷
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/workspace/AIOS \
    UV_LINK_MODE=copy \
    UV_HTTP_TIMEOUT=120 \
    HF_HOME=/opt/hf-cache \
    HF_HUB_OFFLINE=1 \
    EMBEDDING_MODEL_PATH=/opt/hf-cache/models/all-MiniLM-L6-v2 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8

# 系统依赖: C 编译工具链 (Rust 链接也依赖它), 音频库, SSH 接入
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        git \
        curl \
        ca-certificates \
        build-essential \
        libsndfile1 \
        gettext \
        openssh-server \
        rsyslog \
        zsh \
    && rm -rf /var/lib/apt/lists/*

# 容器无法读取 /proc/kmsg，关闭 imklog；log 探针在容器里回退读 /var/log/syslog。
RUN sed -i 's/^module(load="imklog"/#&/' /etc/rsyslog.conf \
    && grep -q '^#module(load="imklog"' /etc/rsyslog.conf

# Rust 工具链: 编译 sysprobe-rs 探针 (edition 2024, 需 rustc >= 1.85)
# 版本固定以保证可复现; 升级时改 RUST_VERSION 并在本地跑通 cargo test
# 走 rsproxy 镜像: 清华镜像只同步 stable 通道, 不提供按版本号固定的清单
# rustfmt / clippy 用于提交前的格式与静态检查
ARG RUST_VERSION=1.100.0
ENV RUSTUP_DIST_SERVER=https://rsproxy.cn \
    RUSTUP_UPDATE_ROOT=https://rsproxy.cn/rustup \
    RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/usr/local/cargo \
    PATH=/usr/local/cargo/bin:$PATH
RUN set -eux; \
    curl --proto '=https' --tlsv1.2 -fsSL https://sh.rustup.rs -o /tmp/rustup-init.sh; \
    sh /tmp/rustup-init.sh -y --no-modify-path --profile minimal \
        --default-toolchain "${RUST_VERSION}" -c rustfmt -c clippy; \
    rm -f /tmp/rustup-init.sh; \
    printf '%s\n' \
        '[source.crates-io]' \
        'replace-with = "rsproxy-sparse"' \
        '' \
        '[source.rsproxy-sparse]' \
        'registry = "sparse+https://rsproxy.cn/index/"' \
        > "${CARGO_HOME}/config.toml"; \
    chmod -R a+rwx "${RUSTUP_HOME}" "${CARGO_HOME}"

# WebIDE 单容器化: 安装 code-server 后, CNB 云原生开发改为在本容器内运行 WebIDE。
# 双容器模式下插件装在平台托管的 code-server 容器中, 出问题无法排查、无法恢复。
RUN curl -fsSL https://code-server.dev/install.sh | sh \
    && code-server --version

# CodeBuddy 插件 (Tencent-Cloud.coding-copilot) 预装进 code-server:
# 优先按 ID 装 (open-vsx), 没有时回退从官方市场下载 VSIX 安装。
# 失败不阻断镜像构建 (打上醒目标记), 保证开发环境仍可启动, 便于下轮修。
RUN set -ux; \
    if ! code-server --install-extension tencent-cloud.coding-copilot; then \
        mkdir -p /tmp/cb-ext; \
        curl -fsSL -m 300 -o /tmp/cb-ext/codebuddy.vsix \
            "https://tencent-cloud.gallery.vsassets.io/_apis/public/gallery/publisher/Tencent-Cloud/extension/coding-copilot/latest/assetbyname/Microsoft.VisualStudio.Services.VSIXPackage"; \
        code-server --install-extension /tmp/cb-ext/codebuddy.vsix \
            && rm -rf /tmp/cb-ext \
            || echo "!!! CODEBUDDY INSTALL FAILED !!!"; \
    fi

# uv: 固定版本, 走国内镜像
ARG UV_VERSION=0.13.3
RUN pip install --no-cache-dir -i https://mirrors.cloud.tencent.com/pypi/simple "uv==${UV_VERSION}"

WORKDIR /workspace

# 不再克隆未打补丁的上游 agiresearch/AIOS 与 Cerebrum;
# 镜像仅安装仓库 AIOS/requirements.txt（剔除上游 Cerebrum git URL）并配合工作区源码运行。
# 这些文件须在 .cnb.yml 的 by 白名单中, 否则 COPY 失败
COPY .ide/constraints.txt /opt/aios-constraints.txt
COPY AIOS/requirements.txt /opt/aios-requirements.txt

# torch 单独安装: CPU 版只在 PyTorch 官方索引
# 不能与 PyPI 混用 --extra-index-url: uv 默认只认首个包含该包的索引,
# PyTorch 索引里的旧版 requests 会遮蔽 PyPI 的新版, 导致解析失败
RUN uv pip install --system --no-cache \
        --index-url https://download.pytorch.org/whl/cpu \
        "torch==2.3.1+cpu"

# 其余依赖: 单次解析, 单层落地, 上一步装好的 torch 会被判定为已满足
# 过滤掉上游 agiresearch/Cerebrum.git，避免覆盖工作区内的补丁版 Cerebrum
RUN grep -v 'agiresearch/Cerebrum\.git' /opt/aios-requirements.txt > /opt/aios-requirements.filtered.txt \
    && uv pip install --system --no-cache \
        --index-url https://mirrors.cloud.tencent.com/pypi/simple \
        -r /opt/aios-requirements.filtered.txt \
        -c /opt/aios-constraints.txt \
    && rm -f /opt/aios-requirements.filtered.txt

# 预留目录: 内容由 .cnb.yml 的 bootstrap 与 model-warmup 写入缓存卷
RUN mkdir -p "${HF_HOME}/hub" "${HF_HOME}/models" \
    && chmod -R 0777 "${HF_HOME}"

# 构建期自检: 镜像不自洽就不必启动
# 工作区 /workspace 在运行期挂载，import aios 与 config.yaml 检查留在 .cnb.yml check 阶段
RUN set -eu; \
    python -V; \
    uv --version; \
    rustc -V; \
    cargo -V; \
    cargo fmt --version; \
    cargo clippy --version; \
    rsyslogd -v | head -1; \
    python -c "import torch; assert torch.__version__.endswith('+cpu'), torch.__version__; print('torch', torch.__version__)"; \
    python -c "import importlib.metadata as m; \
               v = lambda p: tuple(int(x) for x in m.version(p).split('.')[:2]); \
               import numpy, pyarrow, datasets, torch, chromadb, sentence_transformers; \
               assert v('numpy') == (1, 24), m.version('numpy'); \
               assert v('pyarrow') < (21,), m.version('pyarrow'); \
               assert v('datasets') >= (2, 16), m.version('datasets'); \
               print('deps ok:', m.version('numpy'), m.version('pyarrow'), m.version('datasets'))"
