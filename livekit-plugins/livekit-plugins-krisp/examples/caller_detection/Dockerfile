# syntax=docker/dockerfile:1
#
# Container for the Krisp AI Caller Detection connector.
#
# Build from the repository root, because the Krisp plugin is installed from source until
# a release includes AICallerDetector:
#
#   docker build -f livekit-plugins/livekit-plugins-krisp/examples/caller_detection/Dockerfile \
#     -t krisp-caller-detection .
#
#   docker run --env-file .env krisp-caller-detection
ARG PYTHON_VERSION=3.12
FROM python:${PYTHON_VERSION}-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

ARG UID=10001
RUN adduser --disabled-password --gecos "" --home "/home/appuser" \
    --shell "/sbin/nologin" --uid "${UID}" appuser

RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /home/appuser

COPY livekit-plugins/livekit-plugins-krisp /tmp/livekit-plugins-krisp
COPY livekit-plugins/livekit-plugins-krisp/examples/caller_detection/requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt /tmp/livekit-plugins-krisp \
    && rm -rf /tmp/livekit-plugins-krisp

COPY livekit-plugins/livekit-plugins-krisp/examples/caller_detection/connector.py .

USER appuser

ENTRYPOINT ["python", "connector.py"]
CMD ["start"]
