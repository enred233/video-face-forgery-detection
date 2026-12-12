#!/usr/bin/env bash
set -euo pipefail
profile_dir="${COLAB_PROFILE_DIR:-${HOME}/.config/colab-cli/accounts/${COLAB_ACCOUNT:-default}}"
credentials="${profile_dir}/credentials.json"
if [[ ! -r "$credentials" ]]; then
    echo "[ERROR] Missing Colab CLI credential: $credentials" >&2
    exit 1
fi
export GOOGLE_APPLICATION_CREDENTIALS="$credentials"
colab_bin="${COLAB_BIN:-$(command -v colab || echo "${HOME}/.local/bin/colab")}"
exec "$colab_bin" --auth adc --config "${profile_dir}/sessions.json" "$@"
