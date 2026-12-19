#!/bin/bash
#SBATCH --job-name=stage2_contract
#SBATCH --output=output4.log
#SBATCH --error=error4.log
#SBATCH --time=06:00:00
#SBATCH --partition=sheffield
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G

module load Python/3.10.8-GCCcore-12.2.0
source ~/pyrice_marl/venv/bin/activate
cd ~/pyrice_marl
python stage2.py