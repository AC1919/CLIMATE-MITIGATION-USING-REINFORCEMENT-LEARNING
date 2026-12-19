#!/bin/bash
#SBATCH --job-name=stage3
#SBATCH --output=output6.log
#SBATCH --error=error6.log
#SBATCH --time=03:00:00
#SBATCH --partition=sheffield
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G

module load Python/3.10.8-GCCcore-12.2.0
source ~/pyrice_marl/venv/bin/activate
cd ~/pyrice_marl
python Stage_3.py