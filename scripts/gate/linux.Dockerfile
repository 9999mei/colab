# Linux environment for the project gate: `python3 scripts/gate.py --linux` builds this image and
# runs the same gate in it with the repository mounted at /src (acceptance A2).
# Installs only into the image: the colab CLI (for its interpreter), node (static check), and the
# system tools the shell tests use (procps for ps, lsof, curl, git for the report).
FROM python:3.14-slim-bookworm
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/
RUN apt-get update \
    && apt-get install -y --no-install-recommends nodejs lsof procps curl git \
    && rm -rf /var/lib/apt/lists/*
RUN uv tool install google-colab-cli
ENV PATH="/root/.local/bin:${PATH}"
WORKDIR /src
CMD ["python3", "scripts/gate.py"]
