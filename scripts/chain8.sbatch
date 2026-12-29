#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=11:30:00
#SBATCH --output=logs/%x_%j.out
# common test (batch 8). usage: chain8.sbatch F | fore | E <fold> | G6 <fold>
R=$PWD; cd $R; export PYTHONPATH=$R PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2
py(){ l=$1; shift; singularity exec --nv ~/my_container.sif python -m "$@" >> logs/$l.log 2>&1; }
yr(){ case $1 in 1) echo 2006,2007,2008,2010,2011,2012,2016,2017,2019,2020;; 2) echo 2005,2006,2007,2009,2010,2011,2013,2017,2018,2019;; 3) echo 2005,2006,2008,2009,2010,2012,2013,2016,2017,2018,2020;; 4) echo 2005,2007,2008,2009,2011,2012,2013,2016,2018,2019,2020;; esac; }
yi(){ case $1 in 1) echo 2010,2011,2012,2016,2017,2019,2020;; 2) echo 2009,2010,2011,2013,2017,2018,2019;; 3) echo 2009,2010,2012,2013,2016,2017,2018,2020;; 4) echo 2009,2011,2012,2013,2016,2018,2019,2020;; esac; }
k=${2:-0}
case $1 in
F) (py c8_F1 rl1.common --stage F --fold 1; py c8_F3 rl1.common --stage F --fold 3) & (py c8_F2 rl1.common --stage F --fold 2; py c8_F4 rl1.common --stage F --fold 4) & wait;;
fore) for i in 0 1; do py c8_fore$i rl1.common --stage fore --part $i/2 & done; wait;;
E) py c8_enc$k rl1.common --stage enc --fold $k & py c8_enc${k}i rl1.common --stage enc --fold $k --inner & wait
   py c${k}E rl1.vnet --tag c${k}E --years $(yr $k) --qtag Qc$k --updates 8850 --stop 5000 & py c${k}iE rl1.vnet --tag c${k}iE --years $(yi $k) --qtag Qc${k}i --updates 8850 --stop 5000 & wait
   py c8_stopE$k rl1.common --stage stop --kind E --fold $k && py c8_scoreE$k rl1.common --stage score --kind E --ck c${k}E --fold $k;;
G6) py c${k}G6 rl1.vnet --tag c${k}G6 --years $(yr $k) --policy --init c${k}E --updates 1673 --stop 800 --every 100 & py c${k}iG6 rl1.vnet --tag c${k}iG6 --years $(yi $k) --policy --init c${k}iE --updates 1673 --stop 800 --every 100 & wait
   py c8_stopG$k rl1.common --stage stop --kind G6 --fold $k && py c8_scoreG$k rl1.common --stage score --kind G6 --ck c${k}G6 --fold $k;;
N12) py c${k}N1 rl1.vnet --tag c${k}N1 --rich --years $(yr $k) --qtag Qc$k --updates 8850 --stop 5000 & py c${k}N2 rl1.vnet --tag c${k}N2 --long $k --years $(yr $k) --qtag Qc$k --updates 8850 --stop 5000 & wait;;
esac
