#!/bin/bash
#SBATCH --job-name=pyrice_marl
#SBATCH --output=output2.log
#SBATCH --error=error2.log
#SBATCH --time=8:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G

module load Python/3.10.8-GCCcore-12.2.0
source ~/pyrice_marl/venv/bin/activate
cd ~/pyrice_marl
python train_single_agent.py