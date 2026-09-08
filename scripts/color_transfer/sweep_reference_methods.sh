#!/bin/bash
# ============================================================================
# Section E sweep: the 13 reported reference methods, resumable.
# ============================================================================
# Same contract as sweep_color_spaces.sh: every driver skips what is already
# recorded, so the eleven complete methods cost a few seconds of guard calls and
# only the remainder is computed. Run it in the second screen, concurrently.
#
#   screen -dmS colorist-runs-E bash scripts/color_transfer/sweep_reference_methods.sh
# ============================================================================
set -u

cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 1

export COLORIST_IMAGE="${COLORIST_IMAGE:-colorist:production-20260826}"
export COLORIST_RESULTS="${COLORIST_RESULTS:-/data/local/colorist/results_camera_ready}"
export COLORIST_RESULTS_MERGE="${COLORIST_RESULTS_MERGE:-/data/local/colorist/results}"

# The methods Table 2 reports. The drivers for methods that were evaluated but
# never reported (adaattn, diffstyle, diffuseit, the *_extraDG variants) are out
# of scope and are deliberately absent.
METHODS=(adain artflow iecontrast efdm mast sanet styleformer stytr2
         contrimix sgvits stylizing_vit modflows wct2)

echo "=== section E start $(date -Is) ==="
echo "    image=$COLORIST_IMAGE"
echo "    results=$COLORIST_RESULTS"
echo "    merge=$COLORIST_RESULTS_MERGE"

for METHOD in "${METHODS[@]}"; do
    echo "=== $METHOD  $(date -Is) ==="
    bash "scripts/color_transfer/${METHOD}_docker.sh"
done

echo "=== section E done $(date -Is) ==="
