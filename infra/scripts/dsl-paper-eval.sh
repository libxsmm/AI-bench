#!/bin/bash

#SBATCH --job-name=dsl-paper-eval
#SBATCH --partition=emr
#SBATCH --constraint="ddr5600&notrb"
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=10:00:00

set -e

if [ -z "$SLURM_JOB_ID" ]; then
  SLURM_JOB_ID=$(date +%s)
  echo "SLURM_JOB_ID not set, using timestamp $SLURM_JOB_ID"
  SLURM_JOB_PARTITION="none"
  echo "SLURM_JOB_PARTITION not set, using $SLURM_JOB_PARTITION"
fi

if [ ! -z "$1" ] && [ -d "$1" ]; then
  SLURM_SUBMIT_DIR=$(realpath "$1")
  echo "Using provided submit directory $SLURM_SUBMIT_DIR"
else
  SLURM_SUBMIT_DIR=$(pwd)
  echo "SLURM_SUBMIT_DIR not set, using current directory $SLURM_SUBMIT_DIR"
fi

NPROCS=$(grep "cpu cores" /proc/cpuinfo | uniq | awk '{print $4}' | head -n 1)
if [ -z "$NPROCS" ]; then
  echo "Failed to detect cores per socket, falling back to nproc"
  NPROCS=$(nproc)
fi

DUMPED_ENV=0
function dump_env() {
  if [ $DUMPED_ENV -eq 0 ]; then
cat << EOF
Running benchmarks with the following settings:
  SLURM_JOB_PARTITION: $SLURM_JOB_PARTITION
  HOST: $(hostname -s)
  NO_TURBO: $(cat /sys/devices/system/cpu/intel_pstate/no_turbo)
  LD_PRELOAD: $LD_PRELOAD
  OMP_NUM_THREADS: $OMP_NUM_THREADS
  KMP_AFFINITY: $KMP_AFFINITY
  KMP_BLOCKTIME: $KMP_BLOCKTIME
  NUMACTL_CMD: $NUMACTL_CMD

  TORCHINDUCTOR_CACHE_DIR: $TORCHINDUCTOR_CACHE_DIR
  TRITON_HOME: $TRITON_HOME
  TRITON_CACHE_DIR: $TRITON_CACHE_DIR
  CUDA_TILE_CACHE_DIR: $CUDA_TILE_CACHE_DIR

  AIBENCH_REV: $(git rev-parse HEAD)
  AIBENCH_WARMUP: $AIBENCH_WARMUP
  AIBENCH_REP: $AIBENCH_REP
  AIBENCH_CPU_CACHE_SIZE_MIB: $AIBENCH_CPU_CACHE_SIZE_MIB
  AIBENCH_SPECS_DIR: $AIBENCH_SPECS_DIR

  OUTPUT_DIR: $OUTPUT_DIR
EOF
    DUMPED_ENV=1
  fi
}

function env_and_run() {
  # OpenMP configuration for EMR (assumes numa domain is entire socket)
  export LD_PRELOAD=/lib64/libomp.so:/usr/lib64/libtcmalloc.so:$LD_PRELOAD
  export OMP_NUM_THREADS=$NPROCS
  export KMP_AFFINITY=granularity=fine,compact,1,0
  export KMP_BLOCKTIME=1
  export NUMACTL_CMD="numactl -m 0 -C 0-"$((OMP_NUM_THREADS-1))

  # Allocate cache directories for TorchInductor and Triton in workdir
  export TORCHINDUCTOR_CACHE_DIR="$WORKDIR/ti_cache"
  export TRITON_HOME="$WORKDIR/tt_home"
  export TRITON_CACHE_DIR="$WORKDIR/tt_cache"
  export CUDA_TILE_CACHE_DIR="$WORKDIR/ct_cache"

  # AI-bench settings
  export AIBENCH_WARMUP=100
  export AIBENCH_REP=1000
  export AIBENCH_CPU_CACHE_SIZE_MIB=5000

  dump_env
  $NUMACTL_CMD ai-bench --bench --dtype bfloat16 --gflops "$@"

  unset LD_PRELOAD OMP_NUM_THREADS KMP_AFFINITY \
        KMP_BLOCKTIME NUMACTL_CMD TORCHINDUCTOR_CACHE_DIR \
        TRITON_HOME TRITON_CACHE_DIR CUDA_TILE_CACHE_DIR \
        AIBENCH_WARMUP AIBENCH_REP AIBENCH_CPU_CACHE_SIZE_MIB
}

# Prepare the work directory for this job
WORKDIR="$SLURM_SUBMIT_DIR/dsl-paper-eval-$SLURM_JOB_ID"
mkdir -p $WORKDIR

# Build a fresh clone of AI-bench
cd $WORKDIR
git clone --recurse-submodules --branch dsl-paper-eval https://github.com/libxsmm/AI-bench.git
cd AI-bench
uv sync --python 3.12 --extra cpu --extra triton-cpu --extra helion-mlir --extra cutile-cpu

# Filter problems of interest
AIBENCH_DIR=$PWD
export AIBENCH_SPECS_DIR=$AIBENCH_DIR/dsl-paper-eval-specs
mkdir -p $AIBENCH_SPECS_DIR/KernelBench/level2
cd problems/specs/KernelBench/level2
cp   9_Matmul_Subtract_Multiply_ReLU.yaml         \
    12_Gemm_Multiply_LeakyReLU.yaml               \
    14_Gemm_Divide_Sum_Scaling.yaml               \
    29_Matmul_Mish_Mish.yaml                      \
    30_Gemm_GroupNorm_Hardtanh.yaml               \
    33_Gemm_Scale_BatchNorm.yaml                  \
    37_Matmul_Swish_Sum_GroupNorm.yaml            \
    39_Gemm_Scale_BatchNorm.yaml                  \
    40_Matmul_Scaling_ResidualAdd.yaml            \
    41_Gemm_BatchNorm_GELU_ReLU.yaml              \
    53_Gemm_Scaling_Hardtanh_GELU.yaml            \
    56_Matmul_Sigmoid_Sum.yaml                    \
    59_Matmul_Swish_Scaling.yaml                  \
    62_Matmul_GroupNorm_LeakyReLU_Sum.yaml        \
    63_Gemm_ReLU_Divide.yaml                      \
    68_Matmul_Min_Subtract.yaml                   \
    70_Gemm_Sigmoid_Scaling_ResidualAdd.yaml      \
    76_Gemm_Add_ReLU.yaml                         \
    81_Gemm_Swish_Divide_Clamp_Tanh_Clamp.yaml    \
    86_Matmul_Divide_GELU.yaml                    \
    88_Gemm_GroupNorm_Swish_Multiply_Swish.yaml   \
    94_Gemm_BiasAdd_Hardtanh_Mish_GroupNorm.yaml  \
    95_Matmul_Add_Swish_Tanh_GELU_Hardtanh.yaml   \
    97_Matmul_BatchNorm_BiasAdd_Divide_Swish.yaml \
    $AIBENCH_SPECS_DIR/KernelBench/level2/
cd $AIBENCH_DIR

# Create output directory
OUTPUT_DIR="$SLURM_SUBMIT_DIR/dsl-paper-eval-$SLURM_JOB_PARTITION.$SLURM_JOB_ID"
mkdir -p $OUTPUT_DIR

# Enter virtual environment
source .venv/bin/activate

# PyTorch reference (eager mode)
env_and_run --csv "$OUTPUT_DIR/torch-eager.csv"

# TorchInductor
TORCHINDUCTOR_MAX_AUTOTUNE=0 \
env_and_run --torch-compile --csv "$OUTPUT_DIR/torch-compile.csv"
TORCHINDUCTOR_MAX_AUTOTUNE=1 \
env_and_run --torch-compile --csv "$OUTPUT_DIR/torch-compile-max-autotune.csv"

# Triton CPU
env_and_run --triton        --csv "$OUTPUT_DIR/triton.csv"

# Helion via MLIR
env_and_run --helion-mlir   --csv "$OUTPUT_DIR/helion-mlir.csv"

# CuTile
env_and_run --cutile        --csv "$OUTPUT_DIR/cutile.csv"

# MLIR - requires older torch-mlir version
echo "Running MLIR benchmarks with modified environment"
uv sync --python 3.12 --extra cpu --extra triton-cpu --extra mlir --extra cutile-cpu
env_and_run --mlir          --csv "$OUTPUT_DIR/mlir.csv"
