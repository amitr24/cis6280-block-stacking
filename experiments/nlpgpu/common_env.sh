# Sourced by the sbatch scripts. Same environment for smoke test and screen.
BASE=/mnt/nlpgpu-io1/data/$USER/cis6280
. "$BASE/venv/bin/activate"
export HF_HOME=$BASE/hf_cache HF_HUB_DISABLE_XET=1 TMPDIR=$BASE/tmp
export CIS6280_ROOT=$BASE/cis6280-final-project
export CUDA_DEVICE_ORDER=PCI_BUS_ID          # CUDA numbering = nvidia-smi / PCI order
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONUNBUFFERED=1 MPLBACKEND=Agg
# Workers use exactly the GPUs Slurm allocated to this job.
export CIS6280_GPU_IDS=${CIS6280_GPU_IDS:-$CUDA_VISIBLE_DEVICES}
echo "job=$SLURM_JOB_ID node=$SLURMD_NODENAME gpus(slurm)=$CUDA_VISIBLE_DEVICES workers on=$CIS6280_GPU_IDS cpus=$SLURM_CPUS_PER_TASK"
scontrol show node "$SLURMD_NODENAME" | grep -i -E "gres|feature|AllocTRES" || true
nvidia-smi --query-gpu=index,name,pci.bus_id,memory.used,utilization.gpu --format=csv
git -C "$CIS6280_ROOT" rev-parse HEAD
