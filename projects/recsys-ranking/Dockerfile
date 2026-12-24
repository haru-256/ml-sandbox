# Using multi-stage build to slim down the image
FROM --platform=linux/amd64 nvidia/cuda:13.4.3-cudnn-runtime-ubuntu24.04@sha256:534ea2e94fd17f053b4422d094f50a43a7e75a03240c4b89cbe9ad42085ec1c3

# Install uv
COPY --from=ghcr.io/astral-sh/uv:0.11.6@sha256:b1e699368d24c57cda93c338a57a8c5a119009ba809305cc8e86986d4a006754 /uv /uvx /bin/
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy

# Replicate monorepo structure so pyproject.toml's relative path deps resolve.
# pyproject.toml references ../../libs/ml_sandbox_libs, which is outside the build
# context. It is provided via an additional build context.
# vertex-job-runner is in the 'vertex' dependency group and excluded from Docker builds.
WORKDIR /workspace/projects/recsys-ranking

COPY --from=ml_sandbox_libs . /workspace/libs/ml_sandbox_libs
COPY pyproject.toml uv.lock .python-version ./

RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-project --no-dev --extra=gpu

COPY ./src ./src

# Disable runtime uv sync to prevent uv from checking missing editable dependencies at runtime.
ENV UV_NO_SYNC=1

WORKDIR /workspace/projects/recsys-ranking/src
CMD ["uv", "run", "fit.py"]
