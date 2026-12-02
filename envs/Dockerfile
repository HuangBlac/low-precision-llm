ARG WHEEL_SOURCE=scratch
ARG PROFILE=eco-a100
FROM ${WHEEL_SOURCE} AS wheelhouse
FROM ghcr.io/astral-sh/uv:0.13.10@sha256:e6f7bcfb74272969c1540d61db9dca207e65d348554ffd7bf4398495d88f8c9f AS uv
FROM python:3.12.3-bookworm@sha256:76831bb094456f98613115be37cc8d4f9ab0d128467726ed3160044c80546437 AS eco-a100

COPY --from=uv /uv /usr/local/bin/uv
ENV UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy UV_NO_CACHE=1
WORKDIR /opt/gpu-env
COPY sync /usr/local/bin/sync-gpu-env
COPY eco-a100/.python-version eco-a100/pyproject.toml eco-a100/uv.lock ./
RUN --mount=type=bind,from=wheelhouse,target=/wheels \
    if [ -n "$(ls -A /wheels)" ]; then export WHEELHOUSE=/wheels; fi && \
    sync-gpu-env . && .venv/bin/python -c "import torch; print(torch.__version__, torch.version.cuda)"

FROM eco-a100 AS nanogpt-l4
COPY nanogpt-l4/.python-version nanogpt-l4/pyproject.toml nanogpt-l4/uv.lock ./
RUN --mount=type=bind,from=wheelhouse,target=/wheels \
    if [ -n "$(ls -A /wheels)" ]; then export WHEELHOUSE=/wheels; fi && \
    sync-gpu-env . && .venv/bin/python -c "from torchao.float8.float8_linear import Float8Linear"

FROM ${PROFILE} AS environment
ENV PATH="/opt/gpu-env/.venv/bin:${PATH}" VIRTUAL_ENV=/opt/gpu-env/.venv
WORKDIR /workspace
CMD ["python"]
