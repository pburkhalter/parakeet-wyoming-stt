# parakeet-wyoming-stt (voice-stt): speech recognition (Parakeet TDT, Swiss German in, Standard German out) with a
# Wyoming server for Home Assistant (since 1.6.0 with optional end-of-turn detection on onnxruntime; since 1.7.0 a
# second Wyoming port that also stores every take, STT_RECORD_PORT, off unless set) and an OpenAI-compatible HTTP
# endpoint. The engine is parakeet.cpp (ggml) through its C API; it computes with Vulkan (Mesa RADV, AMD GPUs and
# iGPUs) or on the CPU (STT_DEVICE). Build and operation: README.md.
#
# Everything is pinned: base image by digest, Debian packages through a fixed state of
# snapshot.debian.org, the parakeet.cpp release library by sha256, Python packages by requirements.txt with
# sha256. Nothing is compiled here: the library is parakeet.cpp's own release build (GGML_NATIVE=OFF), so the image
# builds on any x86-64 Docker host without a GPU. The models (the GGUF file, Smart Turn and Silero VAD) are NOT in
# the image, they are mounted read-only.
FROM python:3.15-slim-trixie@sha256:08a4c22c92b79ec821a7ad49768480039ee5b7accac3955228e75366e30abc8e

LABEL org.opencontainers.image.title="parakeet-wyoming-stt" \
      org.opencontainers.image.description="Swiss German speech recognition (Parakeet TDT on parakeet.cpp, Vulkan) for Home Assistant over Wyoming, with an OpenAI-compatible HTTP endpoint. Models not included." \
      org.opencontainers.image.source="https://github.com/pburkhalter/parakeet-wyoming-stt" \
      org.opencontainers.image.licenses="MIT"

ARG DEBIAN_SNAPSHOT=20261115T000000Z
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

# Vulkan loader, Mesa and OpenMP (libgomp, needed by the library). Afterwards only the AMD driver (RADV) is
# left: without a GPU, ggml must not find a software Vulkan (lavapipe) and silently compute on the CPU.
RUN set -eu; \
    sed -i -e "s|^URIs: http://deb.debian.org/debian-security\$|URIs: http://snapshot.debian.org/archive/debian-security/${DEBIAN_SNAPSHOT}|" \
           -e "s|^URIs: http://deb.debian.org/debian\$|URIs: http://snapshot.debian.org/archive/debian/${DEBIAN_SNAPSHOT}|" \
           /etc/apt/sources.list.d/debian.sources; \
    grep -q "snapshot.debian.org/archive/debian/${DEBIAN_SNAPSHOT}" /etc/apt/sources.list.d/debian.sources; \
    apt-get -o Acquire::Check-Valid-Until=false -o Acquire::Retries=5 update; \
    apt-get -o Acquire::Retries=5 install -y --no-install-recommends libvulkan1 mesa-vulkan-drivers libgomp1 libstdc++6; \
    rm -rf /var/lib/apt/lists/*; \
    find /usr/share/vulkan/icd.d -type f ! -name 'radeon_icd*' -delete; \
    test -n "$(ls /usr/share/vulkan/icd.d/radeon_icd*)"; \
    mkdir -p /opt/voice-stt; \
    dpkg-query -W -f '${Package}=${Version}\n' | sort > /opt/voice-stt/dpkg-versions.txt

# parakeet.cpp: the release library (one libparakeet.so with ggml and its Vulkan backend inside, MIT).
ARG PARAKEET_VERSION=v0.6.1
ARG PARAKEET_SHA256=52355c4ab9755c1e7326f6e90c365f6ede4597185917abcb307ed1efaa66b9c3
RUN set -eu; \
    mkdir -p /opt/voice-stt/lib; cd /tmp; \
    python -c "import urllib.request as u; u.urlretrieve('https://github.com/mudler/parakeet.cpp/releases/download/${PARAKEET_VERSION}/parakeet-${PARAKEET_VERSION}-lib-linux-vulkan-x64.tar.gz', 'pk.tar.gz')"; \
    echo "${PARAKEET_SHA256}  pk.tar.gz" | sha256sum -c -; \
    tar -xzf pk.tar.gz; \
    install -m 0644 parakeet-${PARAKEET_VERSION}-lib-linux-vulkan-x64/libparakeet.so parakeet-${PARAKEET_VERSION}-lib-linux-vulkan-x64/LICENSE /opt/voice-stt/lib/; \
    echo "parakeet.cpp ${PARAKEET_VERSION} ${PARAKEET_SHA256}" > /opt/voice-stt/lib/VERSION; \
    rm -rf pk.tar.gz parakeet-${PARAKEET_VERSION}-lib-linux-vulkan-x64

WORKDIR /opt/voice-stt
COPY requirements.txt ./
RUN set -eu; \
    pip install --require-hashes --only-binary=:all: --no-deps -r requirements.txt; \
    pip check; \
    norm() { tr 'A-Z_' 'a-z-' | sort; }; \
    grep -E '^[A-Za-z0-9_.-]+==' requirements.txt | sed 's/ .*//' | norm > /tmp/want; \
    pip freeze --exclude pip --exclude setuptools --exclude wheel | norm > /tmp/have; \
    diff /tmp/want /tmp/have; \
    python -c "import ctypes; v = ctypes.CDLL('/opt/voice-stt/lib/libparakeet.so').parakeet_capi_abi_version(); assert v >= 10, v; print('parakeet.cpp C API ABI', v)"; \
    python -c "import soundfile as s; f = s.available_formats(); assert all(k in f for k in ('WAV', 'FLAC', 'OGG', 'MP3')), f; print('libsndfile', s.__libsndfile_version__)"; \
    python -c "import onnxruntime as o; p = o.get_available_providers(); assert 'CPUExecutionProvider' in p, p; print('onnxruntime', o.__version__, p)"; \
    rm -f /tmp/want /tmp/have

COPY VERSION LICENSE THIRD_PARTY_NOTICES.md ./
COPY voice_stt ./voice_stt
COPY tests ./tests
# Unit tests (without the model) while building: a red image is never created.
RUN python -m unittest discover -s tests

# Runtime: no root, caches only in /tmp (the root file system is read-only). OPENBLAS_NUM_THREADS=1: numpy's
# OpenBLAS threads would fight onnxruntime's for the 2 CPUs (Smart Turn features 13 ms instead of 2 ms).
ENV HOME=/tmp XDG_CACHE_HOME=/tmp/cache MESA_SHADER_CACHE_DIR=/tmp/mesa OPENBLAS_NUM_THREADS=1 \
    STT_DEVICE=igpu STT_MODEL=/model/model.gguf STT_PORT=10300 STT_HTTP_PORT=10301
USER 568:568
EXPOSE 10300 10301 10302
CMD ["python", "-m", "voice_stt"]
