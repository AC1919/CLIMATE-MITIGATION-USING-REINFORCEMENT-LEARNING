#!/bin/bash
#SBATCH --job-name=contract_variance
#SBATCH --output=output7.log
#SBATCH --error=error7.log
#SBATCH --time=00:05:00
#SBATCH --partition=sheffield
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G

module load Python/3.10.8-GCCcore-12.2.0
source ~/pyrice_marl/venv/bin/activate
cd ~/pyrice_marl
python plot_variance.py