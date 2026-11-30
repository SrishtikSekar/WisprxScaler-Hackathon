#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cache_dir="$repo_root/build/stt"
revision=79b11911d9d38c4be2fc7dc8b4efeff3324c090f
source_dir="$cache_dir/whisper.cpp-$revision"
build_dir="$cache_dir/cpu-$revision"
server="$build_dir/bin/whisper-server"
models_dir="$cache_dir/models"
asr_model=ggml-large-v3-code-switch-q5_0-mixed.bin
asr_revision=91c21d9b6acd82dd80d56a067d5829bfef73e9de
asr_sha256=6806e7a9ee63aaa1930dd329812863335fe623295572d68888cbc5b9574e24c5
vad_model=ggml-silero-v6.2.0.bin

download() {
    local url="$1" destination="$2"
    printf 'Downloading %s\n' "${destination##*/}" >&2
    curl --fail --location --silent --show-error --retry 3 --connect-timeout 15 \
        --speed-time 60 --speed-limit 1024 \
        --output "$destination.part" "$url"
}

fetch_model() {
    local url="$1" destination="$2" checksum="$3"
    if [[ ! -f "$destination" ]]; then
        download "$url" "$destination"
        if ! printf '%s  %s\n' "$checksum" "$destination.part" | sha256sum --check --status; then
            printf 'Checksum mismatch for %s\n' "${destination##*/}" >&2
            return 1
        fi
        mv -- "$destination.part" "$destination"
    fi
}

build_server() {
    local cmake_bin="${WHISPER_CMAKE:-cmake}"
    if [[ -z "${WHISPER_CMAKE:-}" ]] && ! command -v cmake >/dev/null; then
        cmake_bin="$cache_dir/cmake-tool/cmake/data/bin/cmake"
        if [[ ! -x "$cmake_bin" ]]; then
            python3 -m pip install --no-cache-dir --target "$cache_dir/cmake-tool" --upgrade cmake==4.4.5
        fi
    fi

    local archive="$cache_dir/whisper.cpp-$revision.tar.gz"
    if [[ ! -f "$archive" || ! -f "$source_dir/CMakeLists.txt" ]]; then
        download "https://codeload.github.com/ggml-org/whisper.cpp/tar.gz/$revision" "$archive"
        tar -xzf "$archive.part" -C "$cache_dir"
        mv -- "$archive.part" "$archive"
    fi

    "$cmake_bin" -S "$source_dir" -B "$build_dir" -DCMAKE_BUILD_TYPE=Release \
        -DGGML_NATIVE=ON -DGGML_CUDA=OFF -DWHISPER_BUILD_SERVER=ON -DWHISPER_BUILD_TESTS=OFF
    "$cmake_bin" --build "$build_dir" --config Release --target whisper-server --parallel 4
}

case "${1:-serve}" in
    build|serve) ;;
    *)
        printf 'Usage: %s [build|serve]\n' "$0" >&2
        exit 2
        ;;
esac

mkdir -p -- "$models_dir"
# Serialize bootstrap so concurrent launches cannot read partial downloads or builds.
(
    flock -x 9
    if [[ "${1:-serve}" == build || ! -x "$server" ]]; then
        build_server
    fi
    if [[ "${1:-serve}" == serve ]]; then
        fetch_model "https://huggingface.co/GL3MON/whisper-large-v3-code-switch-lora/resolve/$asr_revision/ggml/$asr_model?download=true" \
            "$models_dir/$asr_model" "$asr_sha256"
        fetch_model "https://huggingface.co/ggml-org/whisper-vad/resolve/main/$vad_model" \
            "$models_dir/$vad_model" 2aa269b785eeb53a82983a20501ddf7c1d9c48e33ab63a41391ac6c9f7fb6987
    fi
) 9>"$cache_dir/setup.lock"

if [[ "${1:-serve}" == serve ]]; then
    exec "$server" --host 127.0.0.1 --port "${WHISPER_PORT:-8081}" \
        --no-gpu --threads "${WHISPER_THREADS:-12}" --vad --vad-model "$models_dir/$vad_model" \
        --model "$models_dir/$asr_model"
fi
