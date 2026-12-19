#!/usr/bin/env bash
# Construit les images multi-architecture (amd64 + arm64) et les pousse sur le registre local.
# Usage :  REGISTRY=192.168.1.10:5001 TAG=v1 ./scripts/build_push.sh
# À lancer depuis la RACINE du repo, sur le laptop.
set -euo pipefail

REGISTRY="${REGISTRY:?définis REGISTRY, ex. 192.168.1.10:5001}"
TAG="${TAG:-v1}"

# Registre en http (non TLS) : buildkit doit être autorisé à y pousser.
CFG="$(mktemp)"
cat > "$CFG" <<TOML
[registry."${REGISTRY}"]
  http = true
  insecure = true
TOML

# QEMU pour construire l'image arm64 sur le laptop x86 (--privileged : requis par binfmt).
docker run --privileged --rm tonistiigi/binfmt --install arm64 >/dev/null

docker buildx rm trading-builder >/dev/null 2>&1 || true
docker buildx create --name trading-builder --driver docker-container \
  --driver-opt network=host --buildkitd-config "$CFG" --use >/dev/null

docker buildx build --platform linux/amd64,linux/arm64 \
  -f model_api/Dockerfile.onnx -t "${REGISTRY}/model-api:${TAG}" --push .

docker buildx build --platform linux/amd64,linux/arm64 \
  -f bot/Dockerfile -t "${REGISTRY}/trading-bot:${TAG}" --push .

echo "OK : ${REGISTRY}/model-api:${TAG} et ${REGISTRY}/trading-bot:${TAG}"
echo "Pense à mettre ce tag dans k8s/kustomization.yaml."
