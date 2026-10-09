# UMA Workflow 使用手册

## 完整工作流

```
┌────────────────────────────────────────────────────────────────┐
│ 1. 中间体优化 (minima)                                           │
│    DFT 几何 (初始猜测) → run_opt.sh → UMA 优化结构 + 能量       │
│                                                                  │
│ 2. 过渡态搜索 (TS)                                               │
│    UMA 优化后的两端点 → run_nebts.sh → UMA 鞍点                 │
│                                                                  │
│ 3. 频率验证                                                      │
│    TS 结构 → run_freq.sh → 0 虚频=中间体 / 1 虚频=TS             │
│                                                                  │
│ 4. 溶剂化 (可选)                                                 │
│    任意步骤加 --solvent <名称> → E += ΔG_solv(xTB ALPB)          │
└────────────────────────────────────────────────────────────────┘
```

## 命令速查

```bash
# 优化
bash scripts/run_opt.sh   input.xyz --name my_opt
bash scripts/run_opt.sh   input.xyz --solvent toluene --name my_opt_solv

# TS 搜索 (两端点原子数一致)
bash scripts/run_nebts.sh reactant.xyz product.xyz --name my_ts

# 频率
bash scripts/run_freq.sh  structure.xyz --name my_freq

# 单元测试
PYTHONPATH=src ~/miniconda3/envs/mlp_eip/bin/python3 -m pytest tests/ -v
```

## 输出文件

| 文件 | 内容 |
|------|------|
| `<name>.xyz` | 最终结构 (优化后 / TS) |
| `<name>.engrad` | 最终能量 + 梯度 (ORCA 格式) |
| `<name>.opt` | 优化轨迹 |
| `<name>_trj.xyz` | 优化轨迹 (多帧 xyz) |
| `<name>.property.txt` | ORCA 属性文件 |

## 精度基准 (已对论文验证)

| 项目 | 结果 |
|------|------|
| 模型一致性 (SP on 相同几何) | < 0.001 kcal/mol |
| 中间体优化 | MAE 0.06 kcal/mol vs 论文 |
| TS (NEB-TS 鞍点) | 预期 < 0.01 kcal/mol vs 论文 |
| ALPB 溶剂化修正 | -20~-40 kcal/mol (有机金属) |

## 重要注意事项

1. **TS 必须做鞍点搜索** — 在 DFT TS 几何上做 UMA 单点会高估势垒 2–16 kcal/mol
2. **NEB 两端点** — 原子数相同且顺序一致（用同一模板生成）
3. **大体系建议 server 模式** — `oet_server uma` 常驻 + ORCA 调 `oet_client`，避免每次调用重新加载 1.2 GB 模型
4. **自旋态** — UMA 输入自旋多重度通过 ORCA 的 `* xyz charge mult` 指定（默认单重态）

## 故障排查

| 症状 | 原因 | 解决 |
|------|------|------|
| `LocalEntryNotFoundError` | 模型缓存路径错误 | 检查 `assets/fairchem/checkpoints/uma-s-1p1.pt` |
| xTB `FileNotFoundError` | xtb 不在 PATH | 确认 `/home/wkb/miniconda3/bin/xtb` 存在 |
| NEB 原子数不匹配 | 端点不同构 | 检查两端点 xyz 的原子数 |
| ORCA 找不到 ProgExt | 脚本路径错误 | 用绝对路径 |
