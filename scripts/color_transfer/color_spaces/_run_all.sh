#!/bin/bash

# The per-space scripts below are addressed repo-root-relative, so this
# dispatcher only worked when run from the repo root. Anchor to this file's
# location so either invocation works.
cd "$(dirname "${BASH_SOURCE[0]}")/../../.." || exit 1

echo 'Starting all color space evaluations...'

echo 'Running RGB...'
bash scripts/color_transfer/color_spaces/rgb_docker.sh
echo '-----------------------------------'

echo 'Running HED...'
bash scripts/color_transfer/color_spaces/hed_docker.sh
echo '-----------------------------------'

echo 'Running HSI...'
bash scripts/color_transfer/color_spaces/hsi_docker.sh
echo '-----------------------------------'

echo 'Running HSD...'
bash scripts/color_transfer/color_spaces/hsd_docker.sh
echo '-----------------------------------'

echo 'Running HSV...'
bash scripts/color_transfer/color_spaces/hsv_docker.sh
echo '-----------------------------------'

echo 'Running LAB...'
bash scripts/color_transfer/color_spaces/lab_docker.sh
echo '-----------------------------------'

echo 'Running LCH...'
bash scripts/color_transfer/color_spaces/lch_docker.sh
echo '-----------------------------------'

echo 'Running LUV...'
bash scripts/color_transfer/color_spaces/luv_docker.sh
echo '-----------------------------------'

echo 'Running YCBCR...'
bash scripts/color_transfer/color_spaces/ycbcr_docker.sh
echo '-----------------------------------'

echo 'Running YDBDR...'
bash scripts/color_transfer/color_spaces/ydbdr_docker.sh
echo '-----------------------------------'

echo 'Running YIQ...'
bash scripts/color_transfer/color_spaces/yiq_docker.sh
echo '-----------------------------------'

echo 'Running YPBPR...'
bash scripts/color_transfer/color_spaces/ypbpr_docker.sh
echo '-----------------------------------'

echo 'Running YUV...'
bash scripts/color_transfer/color_spaces/yuv_docker.sh
echo '-----------------------------------'

echo 'All done.'
