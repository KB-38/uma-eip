#!/usr/bin/env python3
"""
Generate visual comparison between DFT TS and MLP TS guess structures.
Outputs:
  1. HTML report with 3Dmol.js interactive viewer
  2. PNG displacement bar charts (requires matplotlib)
  3. Overlaid XYZ files for external viewing (e.g., VMD, Avogadro)
"""

import os
import sys
import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_ts import parse_xyz, extract_gaussian_final_geometry  # noqa: E402

# 体系目录, 可用 EIP_BASE 环境变量覆盖
BASE = os.environ.get("EIP_BASE", os.getcwd())
OUT_DIR = os.path.join(BASE, "results")
os.makedirs(OUT_DIR, exist_ok=True)

PAIRS = [
    ("Ph/R", "A2.xyz", "A3.xyz", "TSA2-3.log", "gaussian_log", "Ph_R"),
    ("Bu/R", "A2.xyz", "A3.xyz", "TSA2-3.xyz", "xyz", "Bu_R"),
    ("Bu/S", "A2.xyz", "A3.xyz", "TSA2-3.xyz", "xyz", "Bu_S"),
    ("Me/R", "A2.xyz", "A3.xyz", "TSA2-3.log", "gaussian_log", "Me_R"),
    ("Me/S", "A2.xyz", "A3.xyz", "TSA2-3.log", "gaussian_log", "Me_S"),
    ("Ph_PhCl/oS", "2.xyz", "3.xyz", "TS2-3.log", "gaussian_log", "PhPhCl_oS"),
    ("Ph_PhCl/oR", "2-R.xyz", "3-R.xyz", "TS2-3.log", "gaussian_log", "PhPhCl_oR"),
]


def element_aware_align(dft_elem, dft_coords, mlp_elem, mlp_coords):
    """Match atoms by element type, then Kabsch-align. Returns aligned coords."""
    elements = sorted(set(dft_elem))
    n = len(dft_elem)
    matched_indices = np.zeros(n, dtype=int)

    for elem in elements:
        dft_idx = np.array([i for i, e in enumerate(dft_elem) if e == elem])
        mlp_idx = np.array([i for i, e in enumerate(mlp_elem) if e == elem])
        if len(dft_idx) == 1:
            matched_indices[dft_idx[0]] = mlp_idx[0]
        else:
            m = len(dft_idx)
            cost = np.zeros((m, m))
            for i, di in enumerate(dft_idx):
                for j, mj in enumerate(mlp_idx):
                    cost[i, j] = np.sum((dft_coords[di] - mlp_coords[mj])**2)
            row_ind, col_ind = linear_sum_assignment(cost)
            for i, j in zip(row_ind, col_ind):
                matched_indices[dft_idx[i]] = mlp_idx[col_ind[i]]

    mlp_reord = mlp_coords[matched_indices]

    # Kabsch
    P_c = dft_coords.mean(axis=0)
    Q_c = mlp_reord.mean(axis=0)
    H = (dft_coords - P_c).T @ (mlp_reord - Q_c)
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    dft_aligned = (dft_coords - P_c) @ R.T + Q_c  # align DFT to MLP frame

    displacements = np.sqrt(np.sum((dft_aligned - mlp_reord)**2, axis=1))
    rmsd = np.sqrt(np.mean(displacements**2))
    return rmsd, displacements, dft_aligned, mlp_reord, dft_elem


def find_mlp_ts(base_dir, model):
    """Find MLP TS guess files."""
    model_dir = os.path.join(base_dir, f"{model}_eip")
    found = []
    for search_dir in [model_dir, base_dir]:
        if os.path.isdir(search_dir):
            for f in os.listdir(search_dir):
                if f.startswith('ts_') and 'guess.xyz' in f:
                    found.append(os.path.join(search_dir, f))
    return found


def save_overlay_xyz(dft_elem, dft_aligned, mlp_coords, out_path, label):
    """Save an overlaid XYZ file with DFT and MLP structures."""
    n = len(dft_elem)
    atoms_dft = [(f"{e}_DFT", dft_aligned[i]) for i, e in enumerate(dft_elem)]
    atoms_mlp = [(f"{e}_MLP", mlp_coords[i]) for i, e in enumerate(dft_elem)]

    with open(out_path, 'w') as f:
        f.write(f"{n*2}\n")
        f.write(f"Overlay: DFT TS (blue) + MLP TS guess (red) — {label}\n")
        for name, pos in atoms_dft:
            f.write(f"{name:8s} {pos[0]:12.6f} {pos[1]:12.6f} {pos[2]:12.6f}\n")
        for name, pos in atoms_mlp:
            f.write(f"{name:8s} {pos[0]:12.6f} {pos[1]:12.6f} {pos[2]:12.6f}\n")
    print(f"  Saved overlay XYZ: {out_path}")


def generate_single_html(dft_elem, dft_aligned, mlp_coords, disps,
                          label, model, rmsd, out_path):
    """Generate a self-contained HTML file with 3Dmol.js viewer."""

    # Build combined XYZ string for 3Dmol
    n = len(dft_elem)
    xyz_lines = [str(n * 2), f"DFT (blue) vs {model} MLP (red) — {label}  RMSD={rmsd:.3f} A"]
    for i, e in enumerate(dft_elem):
        p = dft_aligned[i]
        xyz_lines.append(f"{e} {p[0]:10.6f} {p[1]:10.6f} {p[2]:10.6f}")
    for i, e in enumerate(dft_elem):
        p = mlp_coords[i]
        xyz_lines.append(f"{e} {p[0]:10.6f} {p[1]:10.6f} {p[2]:10.6f}")
    xyz_str = "\\n".join(xyz_lines)

    # Top 10 displaced atoms
    sorted_idx = np.argsort(disps)[::-1][:10]
    top_displacements = "".join(
        f"<tr><td>{i+1}</td><td>{dft_elem[i]}</td><td>{disps[i]:.4f}</td></tr>"
        for i in sorted_idx
    )

    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>TS Comparison: {label} ({model})</title>
<script src="https://3Dmol.org/build/3Dmol-min.js"></script>
<style>
body {{ font-family: Arial, sans-serif; margin: 20px; background: #f5f5f5; }}
.container {{ max-width: 1000px; margin: 0 auto; }}
.mol-viewer {{ width: 800px; height: 500px; margin: 20px auto;
               border: 1px solid #ccc; position: relative; }}
h1 {{ color: #333; }}
.info {{ background: white; padding: 15px; border-radius: 8px; margin: 10px 0;
        box-shadow: 0 1px 3px rgba(0,0,0,0.1); }}
table {{ border-collapse: collapse; width: 100%; }}
th, td {{ padding: 6px 12px; text-align: left; border-bottom: 1px solid #ddd; }}
th {{ background: #4a90d9; color: white; }}
.good {{ color: green; font-weight: bold; }}
.bad {{ color: red; font-weight: bold; }}
.legend {{ margin-top: 10px; font-size: 0.9em; }}
.legend span {{ display: inline-block; width: 20px; height: 14px;
                margin-right: 5px; vertical-align: middle; }}
.blue {{ background: #4169E1; }}
.red {{ background: #FF4444; }}
</style>
</head>
<body>
<div class="container">
<h1>TS Comparison: {label} — {model} MLP vs DFT</h1>

<div class="info">
  <strong>RMSD:</strong>
  <span class="{'good' if rmsd < 0.5 else 'bad'}">{rmsd:.4f} Å</span>
  &nbsp;|&nbsp; <strong>Max displacement:</strong> {np.max(disps):.4f} Å
  &nbsp;|&nbsp; <strong>Mean displacement:</strong> {np.mean(disps):.4f} Å
</div>

<div class="mol-viewer" id="viewer"></div>
<div class="legend">
  <span class="blue"></span> DFT TS (wb97xd/def2svp) &nbsp;&nbsp;
  <span class="red"></span> {model} MLP TS guess
</div>

<div class="info">
<h3>Top 10 Most Displaced Atoms</h3>
<table>
<tr><th>Atom #</th><th>Element</th><th>Displacement (Å)</th></tr>
{top_displacements}
</table>
</div>

<script>
let viewer = $3Dmol.createViewer("viewer", {{backgroundColor: "white"}});
viewer.addModel("{xyz_str}", "xyz");

// First half: DFT (blue)
let dft_atoms = [];
let n = {n};
for (let i = 0; i < n; i++) dft_atoms.push({{atom: "", elem: "C"}});
viewer.setStyle({{model: 0, serial: dft_atoms.map((_,i) => i)}},
    {{stick: {{radius: 0.15, color: "#4169E1"}}, sphere: {{radius: 0.0}}}});

// Second half: MLP (red)
let mlp_atoms = [];
for (let i = n; i < 2*n; i++) mlp_atoms.push({{atom: "", elem: "C"}});
viewer.setStyle({{model: 0, serial: mlp_atoms.map((_,i) => n + i)}},
    {{stick: {{radius: 0.15, color: "#FF4444"}}, sphere: {{radius: 0.0}}}});

// Highlight most displaced atoms with larger spheres
let top_idx = {list(sorted_idx[:5].tolist())};
viewer.setStyle({{model: 0, serial: top_idx}},
    {{stick: {{radius: 0.2, color: "#4169E1"}}, sphere: {{radius: 0.3, color: "#4169E1"}}}});
viewer.setStyle({{model: 0, serial: top_idx.map(x => x + n)}},
    {{stick: {{radius: 0.2, color: "#FF4444"}}, sphere: {{radius: 0.3, color: "#FF4444"}}}});

viewer.zoomTo();
viewer.render();
</script>
</div>
</body>
</html>"""
    with open(out_path, 'w') as f:
        f.write(html)
    print(f"  Saved HTML viewer: {out_path}")


def generate_displacement_chart(disps, dft_elem, label, model, rmsd, out_path):
    """Generate a per-atom displacement bar chart PNG."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print("  matplotlib not available, skipping chart")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5))

    # Bar chart
    colors = ['#FF4444' if d > 0.5 else '#4169E1' if d > 0.2 else '#4CAF50'
              for d in disps]
    x = np.arange(len(disps))
    ax1.bar(x, disps, color=colors, width=0.8)
    ax1.axhline(y=rmsd, color='orange', linestyle='--', linewidth=1.5,
                label=f'RMSD = {rmsd:.3f} Å')
    ax1.set_xlabel('Atom index')
    ax1.set_ylabel('Displacement (Å)')
    ax1.set_title(f'Per-atom displacement: {label} ({model})\nDFT TS vs MLP TS guess')
    ax1.legend()

    # Histogram
    ax2.hist(disps, bins=30, color='#4169E1', edgecolor='white', alpha=0.8)
    ax2.axvline(x=rmsd, color='orange', linestyle='--', linewidth=2,
                label=f'RMSD = {rmsd:.3f} Å')
    ax2.set_xlabel('Displacement (Å)')
    ax2.set_ylabel('Count')
    ax2.set_title('Displacement distribution')
    ax2.legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved chart: {out_path}")


def main():
    all_results = []

    for pair_dir, r_xyz, p_xyz, ts_file, ts_type, label in PAIRS:
        base_dir = os.path.join(BASE, pair_dir)
        ref_path = os.path.join(base_dir, ts_file)
        if not os.path.exists(ref_path):
            continue

        # Load DFT TS
        if ts_type == 'xyz':
            dft_elem, dft_coords, _, _ = parse_xyz(ref_path)
        else:
            dft_elem, dft_coords = extract_gaussian_final_geometry(ref_path)
        if dft_elem is None:
            continue

        for model in ['uma', 'mace']:
            mlp_files = find_mlp_ts(base_dir, model)
            if not mlp_files:
                continue

            for mlp_path in mlp_files:
                mlp_elem, mlp_coords, _, _ = parse_xyz(mlp_path)

                # Check element composition
                from collections import Counter
                if Counter(dft_elem) != Counter(mlp_elem):
                    print(f"[{label}] {model}: Element composition mismatch, skipping viz")
                    continue

                result = element_aware_align(dft_elem, dft_coords,
                                            mlp_elem, mlp_coords)
                if result is None:
                    continue
                rmsd, disps, dft_aligned, mlp_reord, _ = result

                print(f"\n{'='*60}")
                print(f"  {label} — {model.upper()}")
                print(f"  RMSD: {rmsd:.4f} Å  |  Max disp: {np.max(disps):.4f} Å")
                print(f"{'='*60}")

                # Save overlay XYZ
                overlay_xyz = os.path.join(OUT_DIR, f"{label}_{model}_overlay.xyz")
                save_overlay_xyz(dft_elem, dft_aligned, mlp_reord,
                                overlay_xyz, f"{label} {model}")

                # Generate HTML viewer
                html_path = os.path.join(OUT_DIR, f"{label}_{model}.html")
                generate_single_html(dft_elem, dft_aligned, mlp_reord, disps,
                                    label, model, rmsd, html_path)

                # Generate displacement chart
                chart_path = os.path.join(OUT_DIR, f"{label}_{model}_displacements.png")
                generate_displacement_chart(disps, dft_elem, label, model,
                                           rmsd, chart_path)

                all_results.append((label, model, rmsd, np.max(disps)))

    # Generate summary HTML
    summary_html = os.path.join(OUT_DIR, "summary.html")
    rows = ""
    for label, model, rmsd, maxd in sorted(all_results):
        css_class = 'good' if rmsd < 0.5 else ('warn' if rmsd < 2.0 else 'bad')
        rows += f"""<tr class="{css_class}">
            <td>{label}</td><td>{model}</td>
            <td>{rmsd:.4f}</td><td>{maxd:.4f}</td>
            <td><a href="{label}_{model}.html">3D View</a></td>
            </tr>"""

    with open(summary_html, 'w') as f:
        f.write(f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<title>TS Comparison Summary</title>
<style>
body {{ font-family: Arial, sans-serif; margin: 30px; background: #f5f5f5; }}
.container {{ max-width: 900px; margin: 0 auto; background: white;
             padding: 20px; border-radius: 8px; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }}
h1 {{ color: #333; }}
table {{ border-collapse: collapse; width: 100%; margin-top: 15px; }}
th, td {{ padding: 8px 12px; text-align: left; border-bottom: 1px solid #ddd; }}
th {{ background: #4a90d9; color: white; }}
.good {{ background: #e8f5e9; }}
.warn {{ background: #fff3e0; }}
.bad {{ background: #ffebee; }}
.good td:first-child::after {{ content: " ✓"; color: green; }}
.warn td:first-child::after {{ content: " ⚠"; color: orange; }}
.bad td:first-child::after {{ content: " ✗"; color: red; }}
</style></head><body><div class="container">
<h1>DFT TS vs MLP TS Guess — RMSD Comparison</h1>
<table>
<tr><th>System</th><th>Model</th><th>RMSD (Å)</th><th>Max Disp (Å)</th><th>3D View</th></tr>
{rows}
</table>
<p style="margin-top:20px; color:#666;">
✓ = good (&lt;0.5 Å)  |  ⚠ = moderate (0.5-2.0 Å)  |  ✗ = poor (&gt;2.0 Å)
</p>
<p style="color:#888; font-size:0.85em;">
DFT level: wb97xd/def2svp (SMD, 2-propanol)<br>
MLP: iEIP initial TS guess (before saddle-point refinement)
</p>
</div></body></html>""")
    print(f"\nSummary: {summary_html}")
    print(f"All output in: {OUT_DIR}/")


if __name__ == "__main__":
    main()
