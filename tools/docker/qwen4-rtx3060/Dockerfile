# tools/docker/Dockerfile.src で作ったイメージに、compose 用の入口と設定生成一式を重ねる。build context は tools/
#   docker build -t strata:qwen4-engine --build-arg STRATA_COMMIT=$(git rev-parse HEAD) --build-arg CUDA_ARCHITECTURES=86 \
#       --build-arg STRATA_GEOMETRY=q4_lite --build-arg BUILD_HY4=0 --build-arg BUILD_INKLING=0 --build-arg BUILD_VISION=0 \
#       -f tools/docker/Dockerfile.src .
#   docker build -t ghcr.io/kuwacom/strata-custom:<tag> --build-arg BASE_IMAGE=strata:qwen4-engine \
#       -f tools/docker/qwen4-rtx3060/Dockerfile tools
ARG BASE_IMAGE
FROM ${BASE_IMAGE}
# enpitsu-serve.sh が jq を使う
RUN apt-get update && apt-get install -y --no-install-recommends jq && rm -rf /var/lib/apt/lists/* /var/cache/apt/*
COPY bench/qwen4-rtx3060/enpitsu-serve.sh bench/qwen4-rtx3060/fast-serve.sh \
     bench/qwen4-rtx3060/enpitsu_config.py bench/qwen4-rtx3060/fast_config.py \
     bench/qwen4-rtx3060/enpitsu-presets.json bench/qwen4-rtx3060/fast-presets.tsv bench/qwen4-rtx3060/fast-spec.tsv \
     docker/qwen4-rtx3060/entrypoint.sh /opt/strata/qwen4/
ENV PATH=/opt/strata/terminal/python/bin:$PATH
ENTRYPOINT ["/usr/bin/tini", "--", "bash", "/opt/strata/qwen4/entrypoint.sh"]
