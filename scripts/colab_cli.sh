#!/usr/bin/env bash
set -euo pipefail
profile_dir="${HOME}/.config/colab-cli/accounts/yupan3208"
credentials="${profile_dir}/credentials.json"
if [[ ! -r "$credentials" ]]; then
    echo "[ERROR] Missing yupan3208 credential: $credentials" >&2
    exit 1
fi
export GOOGLE_APPLICATION_CREDENTIALS="$credentials"
exec /home/yupan/.local/bin/colab --auth adc --config "${profile_dir}/sessions.json" "$@"
