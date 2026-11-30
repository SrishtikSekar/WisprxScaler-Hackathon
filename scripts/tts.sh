#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cache_dir="$repo_root/build/tts"
revision=80c7f2835138c62750d76a93d4333c5c5bb6a754
model_dir="$cache_dir/$revision"
base_url="https://huggingface.co/Thanushttk/pocket-tts-multilingual/resolve/$revision"
venv="$cache_dir/.venv"
voice="${POCKET_TTS_VOICE:-$model_dir/voice-24k.wav}"

mkdir -p -- "$model_dir"
(
    flock -x 9
    if [[ ! -x "$venv/bin/pocket-tts" ]]; then
        export UV_CACHE_DIR="$cache_dir/uv-cache"
        export UV_PYTHON_INSTALL_DIR="$cache_dir/python"
        uv venv --allow-existing --python 3.12 "$venv"
        uv pip install --python "$venv/bin/python" --torch-backend cpu 'pocket-tts==4.0.1'
    fi

    files=(config.yaml tokenizer.model model.safetensors)
    if [[ -z "${POCKET_TTS_VOICE:-}" && ! -s "$voice" ]]; then
        files+=(samples/hindi_english.wav)
    fi
    for file in "${files[@]}"; do
        destination="$model_dir/${file##*/}"
        if [[ ! -s "$destination" ]]; then
            printf 'Downloading %s\n' "$file" >&2
            curl --fail --location --silent --show-error --retry 3 --connect-timeout 15 \
                --speed-time 60 --speed-limit 1024 --output "$destination.part" "$base_url/$file?download=true"
            mv -- "$destination.part" "$destination"
        fi
    done
    if [[ -z "${POCKET_TTS_VOICE:-}" && ! -s "$voice" ]]; then
        ffmpeg -nostdin -hide_banner -loglevel error -y -i "$model_dir/hindi_english.wav" \
            -ac 1 -ar 24000 -c:a pcm_s16le -f wav "$voice.part"
        mv -- "$voice.part" "$voice"
    fi
) 9>"$cache_dir/setup.lock"

export OMP_NUM_THREADS="${POCKET_TTS_THREADS:-2}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export HF_HUB_OFFLINE=1
cd -- "$model_dir"
exec "$venv/bin/pocket-tts" serve --host 127.0.0.1 --port "${POCKET_TTS_PORT:-8082}" \
    --config config.yaml --default-voice "$voice"
