import os

# ============================================================
# CPU 线程设置（根据你的 CPU 核心数调整，笔记本建议 4~8）
# ============================================================
num_cpu_threads = '4'
os.environ['OMP_NUM_THREADS'] = num_cpu_threads
os.environ['MKL_NUM_THREADS'] = num_cpu_threads
os.environ['OPENBLAS_NUM_THREADS'] = num_cpu_threads
os.environ['NUMEXPR_NUM_THREADS'] = num_cpu_threads

from fairchem.core import FAIRChemCalculator, pretrained_mlip
from ase.io import read, write
from ase.optimize import LBFGS

# ============================================================
# 配置参数（根据你的体系修改）
# ============================================================
MODEL_FILE = "uma-s-1p1.pt"       # 本地模型权重文件
INPUT_FILE = "input.xyz"           # 输入结构文件
OUTPUT_FILE = "optimized.xyz"      # 优化后的结构
TRAJ_FILE = "opt.traj"             # 优化轨迹（二进制）
TRAJ_XYZ_FILE = "opt_traj.xyz"     # 优化轨迹（可視化）
LOG_FILE = "opt.log"               # 优化日志

CHARGE = 0        # 体系总电荷，根据你的体系修改
SPIN = 1          # 自旋多重度（单重态=1，二重态=2，三重态=3...）
FMAX = 0.025      # 力收敛阈值 (eV/A)，越小越精确但越慢
MAXSTEPS = 500    # 最大优化步数

# ============================================================
# 1. 加载模型
# ============================================================
print("[1/4] 加载 UMA 模型...")
predictor = pretrained_mlip.load_predict_unit(
    path=MODEL_FILE,
    device='cpu'       # 没 GPU 就用 cpu
)
calc = FAIRChemCalculator(predictor, task_name='omol')
print("  模型加载完成\n")

# ============================================================
# 2. 读取结构
# ============================================================
print("[2/4] 读取输入结构...")
atoms = read(INPUT_FILE)
atoms.info['charge'] = CHARGE
atoms.info['spin'] = SPIN
atoms.calc = calc
print(f"  原子数: {len(atoms)}")
print(f"  元素: {set(atoms.get_chemical_symbols())}")
print(f"  电荷: {CHARGE}, 自旋多重度: {SPIN}\n")

# ============================================================
# 3. 结构优化
# ============================================================
print("[3/4] 开始几何优化...")
opt = LBFGS(atoms, trajectory=TRAJ_FILE, logfile=LOG_FILE, alpha=50)
opt.run(fmax=FMAX, steps=MAXSTEPS)
print("  优化完成\n")

# ============================================================
# 4. 保存结果
# ============================================================
print("[4/4] 保存结果...")
write(OUTPUT_FILE, atoms)
print(f"  优化结构已保存至: {OUTPUT_FILE}")
print(f"  最终能量: {atoms.get_potential_energy():.4f} eV")
forces = atoms.get_forces()
print(f"  最大受力: {abs(forces).max():.4f} eV/A")

# 把二进制轨迹转为 xyz 格式方便查看
frames = read(TRAJ_FILE, index=':')
write(TRAJ_XYZ_FILE, frames)
print(f"  优化轨迹已保存至: {TRAJ_XYZ_FILE}")
print(f"  优化日志已保存至: {LOG_FILE}")
print("\n===== 全部完成 =====")
