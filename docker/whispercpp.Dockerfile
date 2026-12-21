# Prebuilt whisper.cpp (CUDA) used by Dockerfile.cuda via
#   COPY --from=ghcr.io/applehat/whispercpp-cuda:<tag> ...
# Built on a fast machine (not the 2-core CI runner) and pushed as
#   ghcr.io/applehat/whispercpp-cuda:v1.9.6
# The workflow_dispatch workflow .github/workflows/whispercpp.yml can rebuild it too.
#
# CUDA 12.6: CUDA 13 dropped Maxwell (sm_5x). Architectures: 52 (Quadro M4000), 61, 75, 86.
ARG CUDA_VERSION=12.6.3

FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu24.04 AS build
ARG WHISPER_CPP_TAG=v1.9.6
ARG CUDA_ARCHS=52;61;75;86
RUN apt-get update && apt-get install -y --no-install-recommends git cmake build-essential binutils \
    && rm -rf /var/lib/apt/lists/*
RUN git clone --depth 1 --branch "${WHISPER_CPP_TAG}" https://github.com/ggml-org/whisper.cpp.git /src
WORKDIR /src
# Shared libs, installed under /opt/whispercpp (bin/ + lib/). GGML_NATIVE=OFF keeps the CPU
# backend portable across host CPUs.
# The CUDA driver library (libcuda.so.1) only exists on machines with the NVIDIA driver.
# Link against the toolkit stub, exposed under its SONAME so the linker can resolve it.
RUN ln -sf /usr/local/cuda/lib64/stubs/libcuda.so /usr/local/cuda/lib64/stubs/libcuda.so.1
RUN cmake -B build -DCMAKE_BUILD_TYPE=Release \
        -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHS}" \
        -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=OFF \
        -DCMAKE_INSTALL_PREFIX=/opt/whispercpp \
        -DCMAKE_INSTALL_RPATH=/opt/whispercpp/lib -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON \
        -DWHISPER_BUILD_TESTS=OFF -DWHISPER_BUILD_SERVER=OFF \
        -DCMAKE_EXE_LINKER_FLAGS="-Wl,-rpath-link,/usr/local/cuda/lib64/stubs" \
    && cmake --build build -j"$(nproc)" --target whisper-cli
RUN mkdir -p /opt/whispercpp/bin /opt/whispercpp/lib \
    && cp -a build/bin/whisper-cli /opt/whispercpp/bin/ \
    && cp -a build/bin/lib*.so* /opt/whispercpp/lib/ \
    && strip --strip-unneeded /opt/whispercpp/bin/whisper-cli \
    && echo "${WHISPER_CPP_TAG}" > /opt/whispercpp/WHISPER_CPP_TAG \
    && echo "${CUDA_ARCHS}" > /opt/whispercpp/CUDA_ARCHS \
    && ls -la /opt/whispercpp/bin /opt/whispercpp/lib

# Minimal carrier image: just the install tree.
FROM scratch
LABEL org.opencontainers.image.source="https://github.com/applehat/plex-clean-filter" \
      org.opencontainers.image.description="Prebuilt whisper.cpp with CUDA (sm_52;61;75;86) for plex-clean-filter"
COPY --from=build /opt/whispercpp /opt/whispercpp

