#!/bin/bash
#SBATCH --job-name=Schedisrun
#SBATCH --partition=intel-128
#SBATCH --nodes=16
#SBATCH --ntasks=16
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --time=15:00:00
#SBATCH --exclude=r1i0n14,r1i2n1,r1i2n2,r1i2n16,r1i1n6,r1i1n13,r1i0n4
#SBATCH --output=schedrun_%j.out
#SBATCH --error=schedrun_%j.err

set -eo pipefail

module purge
module load compilers/gnu/11.2
module load libraries/openmpi/4.1.8-gnu8
module load softwares/julia/1.11.0-pre_compiled
module load softwares/cmake/4.0.0-gnu11


echo "MPI em uso: $(which mpirun) -> $(mpirun --version | head -1)"

cd /home/jacneto/tcc/Modeling-test-judi.jl

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export JULIA_NUM_THREADS=$SLURM_CPUS_PER_TASK
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/home/jacneto/tcc/schedulers/build
export SCHEDIS_JULIA_LIB=/home/jacneto/tcc/schedulers/build/wraps/julia/libScheDIS_Julia_lib.so

CONDA_ENV_DIR="/home/jacneto/tcc/Modeling-test-judi.jl/.CondaPkg/.pixi/envs/default"
export PATH="$CONDA_ENV_DIR/bin:$PATH"
export JULIA_CONDAPKG_BACKEND="Null"
export JULIA_PYTHONCALL_EXE="$CONDA_ENV_DIR/bin/python"
export JULIA_PYTHONCALL_LIB="$CONDA_ENV_DIR/lib/libpython3.12.so"

# --- UCX / InfiniBand (mlx4_0 porta 1) ---

export OMPI_MCA_osc=ucx
export OMPI_MCA_osc_ucx_progress_iterations=10000

export UCX_NET_DEVICES=mlx4_0:1
export UCX_TLS=rc_verbs,ud_verbs,sm,self
export UCX_RC_TIMEOUT=600s
export UCX_UD_TIMEOUT=600s
export UCX_MEMTYPE_CACHE=no
export UCX_ERROR_SIGNALS=SIGILL,SIGBUS,SIGFPE
export UCX_LOG_LEVEL=warn   # info só para depurar

# Confere a porta em todos os nós
srun --ntasks-per-node=1 bash -c 'echo "$(hostname): $(ibv_devinfo -d mlx4_0 | grep -E "state|link_layer" | tr -s " \t\n" " ")"'

# --- Compila wrapper PMPI para progresso RMA no busy-wait do CTWS ---
cat << 'EOF' > .pmpi_progress.c
#include <mpi.h>
#include <unistd.h>

int MPI_Win_unlock(int rank, MPI_Win win) {
    int rc = PMPI_Win_unlock(rank, win);
    int flag = 0;
    for (int i = 0; i < 64; i++) {
        PMPI_Iprobe(MPI_ANY_SOURCE, MPI_ANY_TAG, MPI_COMM_WORLD, &flag, MPI_STATUS_IGNORE);
    }
    usleep(500);
    for (int i = 0; i < 64; i++) {
        PMPI_Iprobe(MPI_ANY_SOURCE, MPI_ANY_TAG, MPI_COMM_WORLD, &flag, MPI_STATUS_IGNORE);
    }
    return rc;
}
EOF
mpicc -shared -fPIC -O2 .pmpi_progress.c -o .pmpi_progress.so -lmpi

# --- Execução ---
for SCHED in LW; do
    echo "Lançando $SCHED..."
    mpirun -np $SLURM_NTASKS --map-by ppr:1:node --bind-to none \
        -x UCX_NET_DEVICES -x UCX_TLS -x UCX_RC_TIMEOUT -x UCX_UD_TIMEOUT \
        -x UCX_MEMTYPE_CACHE -x UCX_ERROR_SIGNALS -x UCX_LOG_LEVEL \
        -x OMPI_MCA_osc -x OMPI_MCA_osc_ucx_progress_iterations \
        -x JULIA_NUM_THREADS -x OMP_NUM_THREADS \
        -x JULIA_CONDAPKG_BACKEND -x JULIA_PYTHONCALL_EXE -x JULIA_PYTHONCALL_LIB -x PATH \
        -x LD_LIBRARY_PATH -x SCHEDIS_JULIA_LIB \
        bash -c '
            if [ "$1" = "LW" ] && [ "${OMPI_COMM_WORLD_RANK:-}" = "0" ]; then
                export OMP_NUM_THREADS=$((OMP_NUM_THREADS - 1))
                echo "[Rank 0] LW detectado: ajustando OMP_NUM_THREADS=$OMP_NUM_THREADS (1 core reservado para leader_thread)"
            fi
            LD_PRELOAD=/home/jacneto/tcc/Modeling-test-judi.jl/.pmpi_progress.so exec julia --project=. test_schedis.jl "$1"
        ' _ "$SCHED"
done
