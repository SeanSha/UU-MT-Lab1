#!/bin/bash
# ------------ 作业账户/集群/分区与资源 ------------
#SBATCH -A uppmax2025-3-5          # -A/--account：项目账户（计费/额度所属项目），需用老师确认的项目编号
#SBATCH -M snowy                    # -M/--clusters：目标集群名称（此处为 snowy），指定在哪个集群提交
#SBATCH -p node                     # -p/--partition：分区/队列（此处为 node，通常表示整节点队列）
#SBATCH -M snowy                    # 再次指定集群 snowy（与上行一致，保持老师模板不改动）
#SBATCH --gres=gpu:1                # --gres：通用资源，此处申请 1 块 GPU（类型由集群默认或作业节点决定）
#SBATCH --time=03:00:00             # --time：墙钟时间上限，格式为 HH:MM:SS（示例为 3 小时）
#SBATCH -J lab1_lstm_job            # -J/--job-name：作业名，方便在队列中识别
#SBATCH -o train_job_%j.out         # -o/--output：标准输出日志文件；%j 为作业 ID 占位符
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=maoxuan.sha.0613@student.uu.se

export CUDA_VISIBLE_DEVICES=0       # 在多 GPU 节点上限制可见 GPU（与 --gres 一起使用更稳妥）

# ---------- 激活 Python 环境 ----------
source /proj/uppmax2025-3-5/private/maoxuan/conda_envs/miniconda3/bin/activate   # 替换为你实际的 Miniconda 初始化脚本路径
conda activate mt25                                                                   # 切换到指定 conda 环境

# ---------- 指定要运行的 Python 脚本 ----------
PYTHON_SCRIPT='nlm.py'          # 训练/运行脚本文件名，若在子目录请写相对/绝对路径

# ---------- 切换到工作目录并运行 ----------
WORKDIR=/home/maoxuan/lab1      # 工作目录（代码与数据所在位置）
cd "$WORKDIR"
python $PYTHON_SCRIPT --cuda    # 启动脚本；显式使用 GPU
