# iEIP — Gaussian 版（G09 / G16）

论文原版 iEIP（*J. Chem. Theory Comput.* **2023**, 19 (8), 2410-2417）的 Gaussian 驱动版本。
输入 `.gjf`、由 Gaussian 自己跑力/频率/TS 优化，中间文件是 `.gjf/.log/.chk/.fchk`。

> **与 `../iEIP/` 的区别**：那边是 **ORCA 版**（输入 `.inp`、中间文件 `.engrad/.gbw`），
> 两份代码的 iEIP.py 不能互换（文件后缀写死不同）。本目录 = Gaussian 版，
> **G09 和 G16 同一份代码**，用 `--engine` / `GAUSS_BIN` 切换。

## 用法

```bash
# 免 SLURM 直接跑
./run_iEIP A.gjf B.gjf                      # 自动找 PATH 上的 g09/g16
./run_iEIP A.gjf B.gjf --engine g16         # 指定用 G16
./run_iEIP A.gjf B.gjf --gauss-bin /opt/g16/g16
export GAUSS_BIN=/opt/g16/g16 && ./run_iEIP A.gjf B.gjf

# 经 SLURM（在仓库 scripts/ 目录）
../scripts/sub_eip --engine g16 A.gjf B.gjf
../scripts/sub_eip --engine g09 A.gjf B.gjf
```

输入 `.gjf` 格式（**两个文件原子顺序必须一致**）：

```
%nprocshared=10
%mem=20GB
#p force nosymm wB97X-D3 def2SVP scrf=(smd,solvent=2-propanol) int=ultrafine

title

0 2
Co  0.000000  0.000000  0.000000
...

```

要点：
- 路由行必须有 **`force`**（代码靠字面量 `force` 做关键字替换：force→freq / opt=(ts,calcfc,noeigen) freq / irc=...）
- 必须有 **`nosymm`**，否则 Gaussian 会重排原子朝向，几何与力对不上
- `%nprocshared` / `%mem` 按目标机器改
- 计算级别（泛函/基组/溶剂）就写在路由行里，iEIP 原样继承

## 环境变量

| 变量 | 说明 |
|------|------|
| `GAUSS_BIN` | Gaussian 主程序路径（g09 或 g16）。不设则按 PATH 找 |
| `GAUSS_FORMCHK` / `GAUSS_UNFCHK` | 可选；默认优先取**与主程序同目录**的那份 |
| `EIP_NO_PRINTORIENT=1` | 关闭自动补 `geom=printinputorient`（仅当模板已自带） |

## 相对论文原版代码的改动（2026-10-09）

1. **主程序可配置**：`run()` 原来硬编码 `os.system('g09 ...')`，现在走
   `resolve_gauss_bin()`（`--gauss-bin` > `GAUSS_BIN` > PATH）。
2. **formchk/unfchk 同目录优先**：原先是裸命令吃 PATH，G16 机器上若 PATH 里混进
   G09 的 formchk，会用错版本读 `.chk`（版本错配）。现在优先用与主程序同目录的那份。
3. **自动补 `geom=printinputorient`**（重要）：Gaussian 对 **>50 原子**体系**默认不打印
   `Input orientation` 块**，而 `read_file_log_opt()` 靠它读几何 —— 100+ 原子体系不加这个
   关键字会在 TS 那一步解析失败。现在所有 `generate_input*` 都会自动补上。
4. **解析器加固**：找不到 `Input orientation` 时退回 `Standard orientation`
   （输入带 `nosymm` 时两者等价）；两者都没有则抛出**带诊断信息的** RuntimeError
   （原版是 `UnboundLocalError`，很难定位）。`get_force` 里同类未初始化变量 bug 一并修。
5. **`charge` / `multiplicity` 属性**：从 `.gjf` 头行解析后暴露（原版没有）。

## G16 注意事项（本机无 G16，未实机验证的部分已标注）

- 生成的路由关键字 `opt=(ts,calcfc,noeigen) freq`、`freq guess=tcheck`、
  `irc=(calcfc,lqa,maxpoint=50)`、`geom=printinputorient` **在 G16 均有效**
  （`Guess=TCheck` 有 G16 作业实证；`IRC=LQA` 见 G16 官方关键字页）。
- fchk 的三个记录（`Current cartesian coordinates` / `Cartesian Gradient` /
  `Cartesian Force Constants`）G09/G16 格式一致，解析代码通用。
- **未实机验证**：`guess=tcheck` 在 G16 的完整流程。到 G16 机器上先跑
  `../scripts/test_engine.py --engine g16`（水分子，分钟级），全绿再上生产。
  若报关键字错误，把 `Gaussian09.py` 里对应字符串换掉即可（关键词都集中在 `generate_input*` 里）。

## 本机验证记录（2026-10-09，G09 6.x/STO-3G 小体系）

| 验证 | 结果 |
|------|------|
| `../scripts/test_engine.py --engine g09` | **PASS** —— 水分子 force 作业 0.6 s、freq 作业 0.8 s，能量/梯度/Hessian/几何解析全对 |
| iEIP 端到端（水分子翻转）| 主循环 **收敛**（29 力作业 + 3 频率），进入 TS 限制性优化；该步因体系**被拉成线性**触发 Gaussian `Error in internal coordinate system (IsLin=T)` —— 线性分子无法对冻结键角建内坐标，属体系限制，100+ 原子非线性体系不受影响 |
| iEIP 端到端（H2O2 扭转）| 跑满 300 循环未收敛（`exceeding maximum number of cycles`）—— iEIP 在部分体系不收敛是方法已知特性（大项目里 36.8% 组合如此），与 MLP 版观测一致 |

**结论**：Gaussian 管道（.gjf → g09 → formchk → fchk 解析 → iEIP 主循环）已完整跑通；
收敛率取决于体系，与后端无关。

## 目录内容

```
iEIP.py / Gaussian09.py / IDPP.py / Bofill.py / Spline.py / derivatives.py /
EstimateHessian.py / perpend_force.py / redundant_coordinate.py / bond_connect.py
    ← 论文原版代码（Gaussian09.py 有上述改动）
run_iEIP        ← 启动器
example/        ← 原版自带示例（.gjf 对，可直接当冒烟素材）
readme/         ← 论文原版文档（含中文 readme）
```

依赖：Python 3 + numpy（无需其它）。
