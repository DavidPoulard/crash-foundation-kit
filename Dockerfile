# Reproducible OpenCourant (OpenRadioss continuation) container for Linux / macOS (via OrbStack or Docker)
# Supports both x86_64 and ARM64 hosts (use --platform=linux/amd64 on Apple Silicon with Rosetta for prebuilt linux64 binaries).
FROM rockylinux:9

ARG OPENCOURANT_VERSION=latest
ENV OPENRADIOSS_PATH=/opt/opencourant
ENV RAD_CFG_PATH=${OPENRADIOSS_PATH}/hm_cfg_files
ENV RAD_H3D_PATH=${OPENRADIOSS_PATH}/extlib/h3d/lib/linux64
ENV LD_LIBRARY_PATH=${OPENRADIOSS_PATH}/extlib/hm_reader/linux64:${RAD_H3D_PATH}:${LD_LIBRARY_PATH}
ENV PATH=${OPENRADIOSS_PATH}/exec:${PATH}

RUN dnf install -y \
        curl \
        tar \
        gzip \
        unzip \
        which \
        python3 \
        python3-pip \
        libgomp \
        libgfortran \
        libxcrypt-compat \
    && dnf clean all

WORKDIR /opt

# Download official OpenCourant prebuilt Linux64 archive from GitHub Releases
# (Fallback instructions for source build are documented in docs/architecture.md)
RUN mkdir -p ${OPENRADIOSS_PATH} && \
    curl -sSL https://api.github.com/repos/OpenCourant/OpenCourant/releases/latest \
      | python3 -c "import sys, json; assets = json.load(sys.stdin).get('assets', []); urls = [a['browser_download_url'] for a in assets if 'linux64' in a['name'].lower() and (a['name'].endswith('.tar.gz') or a['name'].endswith('.zip'))]; print(urls[0] if urls else '')" \
      > /tmp/oc_url.txt && \
    if [ -s /tmp/oc_url.txt ]; then \
      URL=$(cat /tmp/oc_url.txt); \
      echo "Downloading OpenCourant from ${URL}"; \
      curl -L "${URL}" -o /tmp/opencourant_pkg; \
      if echo "${URL}" | grep -q '\.zip$'; then \
        unzip -q /tmp/opencourant_pkg -d ${OPENRADIOSS_PATH}; \
      else \
        tar -xzf /tmp/opencourant_pkg -C ${OPENRADIOSS_PATH} --strip-components=1; \
      fi; \
      rm -f /tmp/opencourant_pkg; \
    else \
      echo "WARNING: No prebuilt linux64 release asset auto-detected. Mount binaries into /opt/opencourant."; \
    fi

WORKDIR /work
ENTRYPOINT ["/bin/bash", "-c"]
