#!/bin/bash
#SBATCH --job-name=stage1_sanctions
#SBATCH --output=output3.log
#SBATCH --error=error3.log
#SBATCH --time=03:00:00
#SBATCH --partition=sheffield
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G

module load Python/3.10.8-GCCcore-12.2.0
source ~/pyrice_marl/venv/bin/activate
cd ~/pyrice_marl
python penalty_sanctions.py