#!/bin/bash
#SBATCH --job-name=JUDI_Distributed
#SBATCH --partition=intel-128
#SBATCH --nodes=4
#SBATCH --ntasks=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --time=15:00:00
#SBATCH --exclude=r1i0n14,r1i2n1,r1i2n2,r1i2n16
#SBATCH --output=out-distributed/judi_%j.out
#SBATCH --error=out-distributed/judi_%j.err

set -eo pipefail

module purge
module load compilers/gnu/11.2
module load libraries/openmpi/4.1.8-gnu8
module load softwares/julia/1.11.0-pre_compiled
module load softwares/cmake/4.0.0-gnu11

cd /home/jacneto/tcc/Modeling-test-judi.jl
mkdir -p out-distributed

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export JULIA_NUM_THREADS=$SLURM_CPUS_PER_TASK
export SRUN_CPUS_PER_TASK=$SLURM_CPUS_PER_TASK
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/home/jacneto/tcc/schedulers/build
export MPLBACKEND=Agg

# Usa diretamente o ambiente Python já instalado em .CondaPkg sem criar/disputar .CondaPkg/lock
CONDA_ENV_DIR="/home/jacneto/tcc/Modeling-test-judi.jl/.CondaPkg/.pixi/envs/default"
export PATH="$CONDA_ENV_DIR/bin:$PATH"
export JULIA_CONDAPKG_BACKEND="Null"
export JULIA_PYTHONCALL_EXE="$CONDA_ENV_DIR/bin/python"
export JULIA_PYTHONCALL_LIB="$CONDA_ENV_DIR/lib/libpython3.12.so"

# --- Execução ---
echo "Lançando Distributed com $SLURM_NTASKS workers..."
julia --project=. test-distributed-nopmap.jl
