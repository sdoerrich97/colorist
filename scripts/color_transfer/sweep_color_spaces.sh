#!/bin/bash
# ============================================================================
# Section D sweep: every colour space, every matching method, resumable.
# ============================================================================
# Runs the 13 per-space drivers back to back. Each one skips the invocations
# already recorded in $COLORIST_RESULTS or $COLORIST_RESULTS_MERGE, so this is
# safe to re-run after a crash or a power cut and costs only the remainder
# (~0.12 s per skipped invocation).
#
# Pair it with sweep_reference_methods.sh in a second screen; the 22 min per
# invocation in scan_completion.py was measured under exactly that concurrent
# load, so the two together finish in the wall clock of the longer one.
#
#   screen -dmS colorist-runs bash scripts/color_transfer/sweep_color_spaces.sh
# ============================================================================
set -u

cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 1

# Pinned so a rebuild cannot split one campaign across two code versions.
export COLORIST_IMAGE="${COLORIST_IMAGE:-colorist:production-20260826}"
export COLORIST_RESULTS="${COLORIST_RESULTS:-/data/local/colorist/results_camera_ready}"
export COLORIST_RESULTS_MERGE="${COLORIST_RESULTS_MERGE:-/data/local/colorist/results}"

# Dispatcher order, so "what is left" from scan_completion.py reads in the order
# it will actually run.
SPACES=(rgb hed hsi hsd hsv lab lch luv ycbcr ydbdr yiq ypbpr yuv)

echo "=== section D start $(date -Is) ==="
echo "    image=$COLORIST_IMAGE"
echo "    results=$COLORIST_RESULTS"
echo "    merge=$COLORIST_RESULTS_MERGE"

for SPACE in "${SPACES[@]}"; do
    echo "=== $SPACE  $(date -Is) ==="
    bash "scripts/color_transfer/color_spaces/${SPACE}_docker.sh"
done

echo "=== section D done $(date -Is) ==="
