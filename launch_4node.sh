#!/bin/bash
# launch_4node.sh
# Run this script on the master node to start training on all nodes.
#
# Usage:
#   bash launch_4node.sh
#   bash launch_4node.sh finetune_xxx.sh
#
# Logs:
#   Master: written by the training script under logs/
#   Worker: /tmp/train_worker_<IP>_<timestamp>.log

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKDIR="${WORKDIR:-$SCRIPT_DIR}"
TRAIN_SCRIPT="${1:-finetune_internvl3_8B_hybrid_multi_node.sh}"
HOSTFILE="$WORKDIR/examples/internvl3/hostfile.txt"
CONDA_PROFILE="${CONDA_PROFILE:-}"
CONDA_ENV="${CONDA_ENV:-}"
SSH_USER="${SSH_USER:-$(id -un)}"
LAUNCH_SCRIPT_DIR="$WORKDIR/.launcher"

# Check that this is running on the master node.
MASTER_IP=$(head -n1 "$HOSTFILE")
LOCAL_IP=""
for ip in $(hostname -I); do
    if [ "$ip" = "$MASTER_IP" ]; then
        LOCAL_IP=$ip
        break
    fi
done

if [ -z "$LOCAL_IP" ]; then
    echo "[launcher] error: this script must run on the master node (IP: $MASTER_IP)"
    echo "[launcher] local IP list: $(hostname -I)"
    exit 1
fi

NNODES=$(wc -l < "$HOSTFILE")
LAUNCH_TS=$(date +%Y%m%d_%H%M%S)

echo "[launcher] ============================================"
echo "[launcher] master node: $MASTER_IP"
echo "[launcher] node count: $NNODES"
echo "[launcher] training script: $TRAIN_SCRIPT"
echo "[launcher] ============================================"

# Collect worker IPs from hostfile, excluding the master.
WORKER_IPS=()
while IFS= read -r ip; do
    [ -n "$ip" ] && [ "$ip" != "$MASTER_IP" ] && WORKER_IPS+=("$ip")
done < <(tail -n +2 "$HOSTFILE")

# Stop training processes on all nodes when interrupted.
cleanup() {
    echo ""
    echo "[launcher] interrupted; stopping all workers..."
    pkill -f pretrain_vlm.py 2>/dev/null
    pkill -f pretrain_transformers.py 2>/dev/null
    for ip in "${WORKER_IPS[@]}"; do
        ssh -n -o StrictHostKeyChecking=no -o ConnectTimeout=5 "${SSH_USER}@${ip}" \
            "tmux kill-session -t train 2>/dev/null; pkill -f pretrain_vlm.py 2>/dev/null; pkill -f pretrain_transformers.py 2>/dev/null" &
    done
    wait
    exit 130
}
trap cleanup QUIT TERM

# Generate per-worker launch scripts on the shared filesystem.
mkdir -p "$LAUNCH_SCRIPT_DIR"

# Forward selected env vars to workers so per-run overrides
# (SYNTHETIC_BURST_LEN, SCHED_SEQ_LEN_CHUNK, STATIC_SEQ_LEN, TRAIN_ITERS, RUN_TAG, ...)
# propagate into the worker shell.
FORWARD_ENV=""
for var in SYNTHETIC_DATA SYNTHETIC_MIN_LEN SYNTHETIC_MAX_LEN SYNTHETIC_NUM_BATCHES \
           SYNTHETIC_VOCAB_SIZE SYNTHETIC_SEED SYNTHETIC_LENGTH_DIST \
           SYNTHETIC_WITH_VISION SYNTHETIC_VISION_RATIO SYNTHETIC_TILE_TOKENS \
           SYNTHETIC_TILE_HW SYNTHETIC_IMG_TOKEN_ID SYNTHETIC_BURST_LEN \
           SYNTHETIC_TOKEN_BUDGET_PER_GPU SCHED_SEQ_LEN_CHUNK \
           STATIC_SEQ_LEN TRAIN_ITERS RUN_TAG SCHEDULE_MODE HYBRID_PARALLEL \
           SYNTHETIC_BURST_PROB \
           SYNTHETIC_CLUSTER_SIZE SYNTHETIC_BURST_NOISE SYNTHETIC_BURST_FALLBACK \
           MASTER_PORT HCCL_IF_BASE_PORT LR CP MBS GRAD_ACC_STEP FCP_COST_MODEL \
           FCP_PROFILE_ON_INIT FCP_PROFILE_SEQ_LENGTHS; do
    val="${!var}"
    if [ -n "$val" ]; then
        FORWARD_ENV+="export ${var}=${val}"$'\n'
    fi
done

for ip in "${WORKER_IPS[@]}"; do
    REMOTE_LOG="/tmp/train_worker_${ip}_${LAUNCH_TS}.log"
    WORKER_SCRIPT="$LAUNCH_SCRIPT_DIR/worker_${ip}.sh"

cat > "$WORKER_SCRIPT" << WORKEREOF
#!/bin/bash
if [ -n "$CONDA_ENV" ]; then
    export PATH=$CONDA_ENV/bin:\$PATH
    export LD_LIBRARY_PATH=$CONDA_ENV/lib:\$LD_LIBRARY_PATH
fi
${FORWARD_ENV}cd $WORKDIR
bash $TRAIN_SCRIPT 2>&1 | tee $REMOTE_LOG
WORKEREOF
    chmod +x "$WORKER_SCRIPT"

    echo "[launcher] starting worker $ip  (log -> ${SSH_USER}@${ip}:${REMOTE_LOG})"
    ssh -n -o StrictHostKeyChecking=no "${SSH_USER}@${ip}" \
        "tmux kill-session -t train 2>/dev/null; tmux new-session -d -s train 'bash $WORKER_SCRIPT'"
done

echo "[launcher] all workers started in the background; starting master in 2 seconds..."
sleep 2

# Run the master process in the foreground.
cd "$WORKDIR"
if [ -n "$CONDA_PROFILE" ]; then
    source "$CONDA_PROFILE"
fi
if [ -n "$CONDA_ENV" ]; then
    conda activate "$CONDA_ENV"
fi
bash "$TRAIN_SCRIPT"
