#!/usr/bin/env bash
# Environment for the navigation application: a `habitat` conda env (python 3.9, the version the
# habitat-sim conda builds target) and the released DD-PPO PointNav checkpoints.
# Needs internet access. Re-runnable: existing pieces are kept.
#
#   bash applications/navigation/setup_env.sh [CKPT_DIR]
#
# CKPT_DIR (default: $NAV_CKPTS, else ./nav_out/ckpts) receives the DD-PPO checkpoints.
# ENV_NAME (default: habitat) names the conda env. TORCH_INDEX_URL selects the PyTorch wheel index
# (default: CUDA 12.4 wheels); set it to match your CUDA runtime.
set -eo pipefail

ENV_NAME=${ENV_NAME:-habitat}
CKPT_DIR=${1:-${NAV_CKPTS:-nav_out/ckpts}}
TORCH_INDEX_URL=${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu124}

command -v conda > /dev/null || { echo "conda not found on PATH"; exit 1; }
source "$(conda info --base)/etc/profile.d/conda.sh"

echo "=== conda env ${ENV_NAME}"
if ! conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
  conda create -y -n "${ENV_NAME}" --override-channels -c conda-forge python=3.9
fi
# headless (EGL) build with Bullet; the build string pins the exact habitat-sim 0.3.3 package
conda install -y -n "${ENV_NAME}" --override-channels -c aihabitat -c conda-forge \
  "habitat-sim=0.3.3=py3.9_headless_bullet_linux_acbe6f4922e68145e401e55c30f9dfea460a3f24" "numpy=1.26.4"
conda activate "${ENV_NAME}"

python -m pip install --upgrade pip
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url "${TORCH_INDEX_URL}"
python -m pip install habitat-lab==0.3.320250127
if ! python -m pip install habitat-baselines==0.3.320250127; then
  echo "habitat-baselines full install failed; installing without dependencies plus the runtime packages it needs"
  python -m pip install --no-deps habitat-baselines==0.3.320250127
  python -m pip install tensorboard lmdb threadpoolctl moviepy
fi
python -m pip install "numpy==1.26.4" trimesh open3d scipy matplotlib pillow imageio pyquaternion

echo "=== import check"
python - <<'EOF'
import numpy, torch, habitat_sim, habitat, habitat_baselines, trimesh, open3d
from habitat_baselines.rl.ddppo.policy.resnet_policy import PointNavResNetPolicy  # noqa: F401
print("numpy", numpy.__version__, "| torch", torch.__version__, torch.version.cuda, "| habitat_sim", habitat_sim.__version__,
      "| habitat", habitat.__version__, "| baselines", habitat_baselines.__version__,
      "| trimesh", trimesh.__version__, "| open3d", open3d.__version__)
EOF

echo "=== DD-PPO checkpoints -> ${CKPT_DIR}"
mkdir -p "${CKPT_DIR}"
BASE=https://dl.fbaipublicfiles.com/habitat/data/baselines/v1/ddppo/ddppo-models
for f in gibson-2plus-resnet50.pth gibson-2plus-mp3d-train-val-test-se-resneXt50-rgb.pth; do
  [ -s "${CKPT_DIR}/${f}" ] || curl -fsS -L -o "${CKPT_DIR}/${f}" "${BASE}/${f}"
  ls -la "${CKPT_DIR}/${f}"
done
echo "=== done. Activate with: conda activate ${ENV_NAME}"
