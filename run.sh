#!/bin/bash
set -e

IMAGE="tom-env"
CONTAINER="tom-session"

usage() {
    echo "Uso: ./run.sh [--build] [--gpu]"
    echo "  --build  forza la rebuild dell'immagine"
    echo "  --gpu    abilita il passthrough GPU (richiede nvidia-container-toolkit)"
    exit 0
}

BUILD=0
GPU_FLAG=""

for arg in "$@"; do
    case $arg in
        --build) BUILD=1 ;;
        --gpu)   GPU_FLAG="--gpus all" ;;
        --help)  usage ;;
        *) echo "Argomento sconosciuto: $arg"; usage ;;
    esac
done

# Build se l'immagine non esiste o se --build è passato
if [ "$BUILD" -eq 1 ] || ! docker image inspect "$IMAGE" > /dev/null 2>&1; then
    echo ">>> Building $IMAGE..."
    docker build -t "$IMAGE" .
fi

echo ">>> Avvio container (ctrl+D o exit per uscire)..."
# Use a unique name so multiple containers can run simultaneously
NAME="${CONTAINER}-$$"
docker run --rm -it \
    $GPU_FLAG \
    --shm-size 2g \
    --name "$NAME" \
    -v "$(pwd)":/workspace \
    -w /workspace \
    "$IMAGE" bash