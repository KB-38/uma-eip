import os

# ============================================================
# CPU 线程设置
# ============================================================
num_cpu_threads = '4'
os.environ['OMP_NUM_THREADS'] = num_cpu_threads
os.environ['MKL_NUM_THREADS'] = num_cpu_threads
os.environ['OPENBLAS_NUM_THREADS'] = num_cpu_threads
os.environ['NUMEXPR_NUM_THREADS'] = num_cpu_threads

from fairchem.core import FAIRChemCalculator, pretrained_mlip
from ase.io import read, write
from ase.optimize import LBFGS
from ase.mep import NEB
from ase.units import kcal, mol
import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# 配置参数（根据你的体系修改）
# ============================================================
MODEL_FILE = "uma-s-1p1.pt"

REACTANT_FILE = "reactant.xyz"      # 反应物结构（优化好的）
PRODUCT_FILE = "product.xyz"        # 产物结构（未优化也可以，脚本会先优化）
REACTANT_OPT_FILE = "reactant_optimized.xyz"
PRODUCT_OPT_FILE = "product_optimized.xyz"
NEB_PATH_FILE = "neb_final_path.xyz"
NEB_TRAJ_FILE = "neb.traj"
NEB_TRAJ_XYZ = "neb_traj.xyz"
NEB_PLOT_FILE = "neb_energy_profile.png"

CHARGE = 0          # 体系总电荷
SPIN = 1            # 自旋多重度
FMAX_GEO = 0.025    # 单点结构优化的力收敛阈值
FMAX_NEB = 0.2      # NEB 力收敛阈值（可以设大一点，节省时间）
MAXSTEPS_GEO = 500  # 单点优化的最大步数
MAXSTEPS_NEB = 2000 # NEB 的最大步数
NUM_IMAGES = 10     # NEB 插点数：越多路径越光滑，但更慢更吃内存
                    # 每个 image 大约占 800MB 内存，10 个 ≈ 8GB

# ============================================================
# 1. 加载模型
# ============================================================
print("[1/5] 加载 UMA 模型...")
predictor = pretrained_mlip.load_predict_unit(
    path=MODEL_FILE,
    device='cpu'
)
print("  模型加载完成\n")

# ============================================================
# 2. 读取反应物 & 产物
# ============================================================
print("[2/5] 读取反应物与产物结构...")
reactant = read(REACTANT_FILE)
product = read(PRODUCT_FILE)

reactant.info['charge'] = CHARGE
reactant.info['spin'] = SPIN
product.info['charge'] = CHARGE
product.info['spin'] = SPIN

print(f"  反应物: {len(reactant)} atoms")
print(f"  产物:   {len(product)} atoms")

if len(reactant) != len(product):
    raise RuntimeError(
        f"原子数不一致！反应物 {len(reactant)} vs 产物 {len(product)}。\n"
        "NEB 要求两个结构原子数相同且顺序一致。"
    )
print("  原子数一致，OK\n")

# ============================================================
# 3. 对反应物和产物分别做几何优化
# ============================================================
print("[3/5] 优化反应物...")
calc_react = FAIRChemCalculator(predictor, task_name='omol')
reactant.calc = calc_react
opt_react = LBFGS(reactant, logfile='reactant_opt.log', alpha=50)
opt_react.run(fmax=FMAX_GEO, steps=MAXSTEPS_GEO)
write(REACTANT_OPT_FILE, reactant)
print(f"  反应物能量: {reactant.get_potential_energy():.4f} eV\n")

print("[3/5] 优化产物...")
calc_prod = FAIRChemCalculator(predictor, task_name='omol')
product.calc = calc_prod
opt_prod = LBFGS(product, logfile='product_opt.log', alpha=50)
opt_prod.run(fmax=FMAX_GEO, steps=MAXSTEPS_GEO)
write(PRODUCT_OPT_FILE, product)
print(f"  产物能量: {product.get_potential_energy():.4f} eV\n")

# ============================================================
# 4. NEB 搜索最小能量路径
# ============================================================
print(f"[4/5] 开始 NEB 搜索（共 {NUM_IMAGES + 2} 个结构）...")
print("  → 插入了反应物、产物之间的路径，越往下跑越可靠")

# 构建 NEB images 列表
images = [reactant]
for i in range(NUM_IMAGES):
    image = reactant.copy()
    image.info.update({'charge': CHARGE, 'spin': SPIN})
    image.calc = FAIRChemCalculator(predictor, task_name='omol')
    images.append(image)
images.append(product)

# 线性插值，生成初始路径
neb = NEB(images)
neb.interpolate()

# 优化 NEB 路径
neb_opt = LBFGS(neb, logfile='neb_opt.log', trajectory=NEB_TRAJ_FILE)
neb_opt.run(fmax=FMAX_NEB, steps=MAXSTEPS_NEB)

print("  NEB 搜索完成\n")

# ============================================================
# 5. 保存结果 & 画能量曲线
# ============================================================
print("[5/5] 保存结果...")
write(NEB_PATH_FILE, images)
print(f"  NEB 路径已保存至: {NEB_PATH_FILE}")

frames = read(NEB_TRAJ_FILE, index=':')
write(NEB_TRAJ_XYZ, frames)
print(f"  NEB 轨迹已保存至: {NEB_TRAJ_XYZ}")

# 画能量曲线
energies = np.array([atoms.get_total_energy() / (kcal / mol) for atoms in images])
energies_rel = energies - energies[0]

distances = [0.0]
cumulative = 0.0
for i in range(len(images) - 1):
    cumulative += np.linalg.norm(
        images[i + 1].get_positions() - images[i].get_positions()
    )
    distances.append(cumulative)

plt.figure(figsize=(10, 6))
plt.plot(distances, energies_rel, marker='o', linestyle='-', color='steelblue')
plt.xlabel('Distance along Reaction Path (Angstrom)')
plt.ylabel('Relative Energy (kcal/mol)')
plt.title('NEB Energy Profile')
plt.grid(True)
plt.tight_layout()
plt.savefig(NEB_PLOT_FILE, dpi=300)
plt.close()
print(f"  能量曲线已保存至: {NEB_PLOT_FILE}")

# 找到能量最高点（过渡态初猜）
max_idx = np.argmax(energies_rel)
print(f"\n  路径能量范围: {energies_rel.min():.2f} ~ {energies_rel.max():.2f} kcal/mol")
print(f"  能量最高点: 第 {max_idx + 1} 帧 (相对反应物 +{energies_rel[max_idx]:.2f} kcal/mol)")
print(f"  → 第 {max_idx + 1} 帧就是过渡态初猜，在 {NEB_PATH_FILE} 中查看")

print("\n===== 全部完成 =====")
print("提示：用 Avogadro/VMD 打开 neb_final_path.xyz 可以逐帧查看反应路径。")
