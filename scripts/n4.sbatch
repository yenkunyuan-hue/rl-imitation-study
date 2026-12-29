#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=11:30:00
#SBATCH --output=logs/%x_%j.out
# batch 9, N4: E with the outlook of the own module, two folds on one card. usage: n4.sbatch 1 2
R=$PWD; cd $R; export PYTHONPATH=$R PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2
yr(){ case $1 in 1) echo 2006,2007,2008,2010,2011,2012,2016,2017,2019,2020;; 2) echo 2005,2006,2007,2009,2010,2011,2013,2017,2018,2019;; 3) echo 2005,2006,2008,2009,2010,2012,2013,2016,2017,2018,2020;; 4) echo 2005,2007,2008,2009,2011,2012,2013,2016,2018,2019,2020;; esac; }
for k in "$@"; do singularity exec --nv ~/my_container.sif python -m rl1.vnet --tag c${k}N4 --own $k --years $(yr $k) --qtag Qc$k --updates 8850 --stop 5000 >> logs/c${k}N4.log 2>&1 & done; wait
