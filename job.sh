#!/bin/bash

### Directivas para el gestor de colas
#SBATCH --job-name=NBODY
#SBATCH -D .
#SBATCH --output=submit-NBODY.sh.o%j
#SBATCH --error=submit-NBODY.sh.e%j
#SBATCH -A cuda
#SBATCH -p cuda

## SOLO 1 DE LAS TRES OPCIONES PUEDE ESTAR ACTIVA
## OPCION A: Usamos la RTX 4090
##SBATCH --qos=cuda4090  
##SBATCH --gres=gpu:rtx4090:1

## OPCION B: Usamos las 4 RTX 3080
##SBATCH --qos=cuda3080  
##SBATCH --gres=gpu:rtx3080:4

## OPCION C: Usamos 1 RTX 3080
#SBATCH --qos=cuda3080  
#SBATCH --gres=gpu:rtx3080:1

export PATH=/Soft/cuda/13.3/bin:$PATH
export LD_LIBRARY_PATH=/Soft/cuda/13.3/lib64:$LD_LIBRARY_PATH

export TMPDIR="$PWD/nsys_tmp_${SLURM_JOB_ID:-$$}"
mkdir -p "$TMPDIR"


#./nbody_rows.exe 4096 10 0 'S'
#./nbody_cols.exe 4096 10 0 'S'
#./nbody_elem.exe 4096 10 0 'S'
./nbody_4GPU.exe 4096 10 0 'S'

nsys profile --output=report-cuda --force-overwrite=true --trace=cuda --stats=true ./nbody_4GPU.exe 65536 10 0 'N' && \
nsys stats --force-export=true --report cuda_gpu_trace report-cuda.nsys-rep

rm -rf "$TMPDIR"
