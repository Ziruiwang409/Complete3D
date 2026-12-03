#!/usr/bin/env bash
# Point-goal navigation on a laser scan (S) and on a reconstruction of the same scene (R):
# stages -> episodes -> map metrics -> agents on both arms -> report.
# Run inside the `habitat` conda env (setup_env.sh). Every stage skips work that is already done.
#
#   bash applications/navigation/run_navigation.sh \
#       --scan_root <scannetpp>/data --recon_root <reconstruction dir> --out <nav_out> \
#       [--run <name>] [--scene_list scenes.txt | --scenes "id1 id2"] \
#       [--agents "ddppo_depth ddppo_rgb oracle"] [--ckpts <dir>] [--gpu 0] [--stage all|prep|agents|report] [--force]
#
#   --scan_root   <scan_root>/<scene>/scans/mesh_aligned_0.05.ply
#   --recon_root  <recon_root>/<scene>/mesh.ply, in the frame of the laser scan
#   --run         label of the reconstruction; results go to <out>/results/<run>/ (default: recon)
#   --stage       prep = stages, episodes, map metrics (CPU); agents = policy rollouts (GPU, EGL); report = tables
set -uo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RUN=recon; AGENTS="ddppo_depth ddppo_rgb oracle"; GPU=0; STAGE=all; FORCE=""; SCENE_LIST=""; SCENES=""
SCAN_ROOT=""; RECON_ROOT=""; OUT=""; CKPTS=""
while [ $# -gt 0 ]; do
  case "$1" in
    --scan_root) SCAN_ROOT=$2; shift 2 ;;
    --recon_root) RECON_ROOT=$2; shift 2 ;;
    --out) OUT=$2; shift 2 ;;
    --run) RUN=$2; shift 2 ;;
    --scene_list) SCENE_LIST=$2; shift 2 ;;
    --scenes) SCENES=$2; shift 2 ;;
    --agents) AGENTS=$2; shift 2 ;;
    --ckpts) CKPTS=$2; shift 2 ;;
    --gpu) GPU=$2; shift 2 ;;
    --stage) STAGE=$2; shift 2 ;;
    --force) FORCE=--force; shift ;;
    -h|--help) sed -n '2,16p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "unknown argument: $1"; exit 2 ;;
  esac
done
[ -n "$SCAN_ROOT" ] && [ -n "$RECON_ROOT" ] && [ -n "$OUT" ] || { echo "--scan_root, --recon_root and --out are required"; exit 2; }

export NAV_SCAN_ROOT=$SCAN_ROOT NAV_RECON_ROOT=$RECON_ROOT NAV_OUT=$OUT NAV_RUN=$RUN
[ -n "$CKPTS" ] && export NAV_CKPTS=$CKPTS
export MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet PYTHONUNBUFFERED=1

SEL=()
if [ -n "$SCENES" ]; then
  # shellcheck disable=SC2206
  SEL=(--scenes $SCENES)
elif [ -n "$SCENE_LIST" ]; then
  SEL=(--scene_list "$SCENE_LIST")
fi
# report.py takes a scene list file only; with --scenes it reports every scene that has results
REPORT_SEL=()
[ -n "$SCENE_LIST" ] && [ -z "$SCENES" ] && REPORT_SEL=(--scene_list "$SCENE_LIST")

RC=0
if [ "$STAGE" = all ] || [ "$STAGE" = prep ]; then
  echo "########## stages: laser scan (S)"
  python "$HERE/export_stage.py" --arm S ${SEL[@]+"${SEL[@]}"} $FORCE || { echo "stage export (S) reported failures"; RC=1; }
  echo "########## stages: reconstruction (R, ${RUN})"
  python "$HERE/export_stage.py" --arm R --run "$RUN" ${SEL[@]+"${SEL[@]}"} $FORCE || { echo "stage export (R) reported failures"; RC=1; }
  echo "########## episodes"
  python "$HERE/episodes.py" --run "$RUN" ${SEL[@]+"${SEL[@]}"} $FORCE || { echo "episode sampling reported failures"; RC=1; }
  echo "########## map metrics"
  python "$HERE/map_metrics.py" --run "$RUN" ${SEL[@]+"${SEL[@]}"} $FORCE || { echo "map metrics reported failures"; RC=1; }
fi
if [ "$STAGE" = all ] || [ "$STAGE" = agents ]; then
  for AG in $AGENTS; do for ARM in S R; do
    echo "########## agent ${AG}, arm ${ARM}"
    python "$HERE/run_agent.py" --arm "$ARM" --run "$RUN" --agent "$AG" --gpu "$GPU" ${SEL[@]+"${SEL[@]}"} $FORCE \
      || { echo "agent ${AG} on arm ${ARM} reported failures"; RC=1; }
  done; done
fi
if [ "$STAGE" = all ] || [ "$STAGE" = agents ] || [ "$STAGE" = report ]; then
  echo "########## report"
  python "$HERE/report.py" --run "$RUN" ${REPORT_SEL[@]+"${REPORT_SEL[@]}"} || { echo "report failed"; RC=1; }
fi
exit $RC
