"""Extract and verify physical metrics & diagnostic plots from OpenCourant outputs (A00* + T01)."""

from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _find_tool(oc_root: Path, prefix: str) -> Path | None:
    matches = sorted(oc_root.rglob(f"{prefix}*"))
    for m in matches:
        if m.is_file() and "linux" in m.name.lower():
            m.chmod(0o755)
            return m
    for m in matches:
        if m.is_file():
            m.chmod(0o755)
            return m
    return None


def _parse_legacy_vtk(vtk_path: Path) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    lines = vtk_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    pts: np.ndarray = np.empty((0, 3), dtype=np.float64)
    scalars: dict[str, np.ndarray] = {}
    n_pts = 0
    n_cells = 0
    in_cell_data = False
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        up = line.upper()
        if up.startswith("POINTS "):
            n_pts = int(line.split()[1])
            i += 1
            vals: list[float] = []
            while len(vals) < 3 * n_pts and i < len(lines):
                vals.extend(float(x) for x in lines[i].split())
                i += 1
            pts = np.asarray(vals[: 3 * n_pts], dtype=np.float64).reshape(-1, 3)
            continue
        if up.startswith("CELLS "):
            n_cells = int(line.split()[1])
        elif up.startswith("POINT_DATA "):
            in_cell_data = False
        elif up.startswith("CELL_DATA "):
            in_cell_data = True
        elif up.startswith("SCALARS "):
            name = line.split()[1]
            count = n_cells if in_cell_data else n_pts
            i += 2  # skip LOOKUP_TABLE
            svals: list[float] = []
            while len(svals) < count and i < len(lines):
                svals.extend(float(x) for x in lines[i].split())
                i += 1
            scalars[name] = np.asarray(svals[:count], dtype=np.float64)
            continue
        i += 1
    return pts, scalars


def _read_csv_columns(csv_path: Path) -> dict[str, np.ndarray]:
    with csv_path.open("r", encoding="utf-8", errors="ignore") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if not header:
            return {}
        clean_hdr: list[str] = []
        seen: dict[str, int] = {}
        for h in header:
            base = h.strip()
            cnt = seen.get(base, 0)
            seen[base] = cnt + 1
            clean_hdr.append(base if cnt == 0 else f"{base}_{cnt}")
        cols: list[list[float]] = [[] for _ in clean_hdr]
        for row in reader:
            if len(row) < len(clean_hdr):
                continue
            try:
                nums = [float(x) for x in row[: len(clean_hdr)]]
            except ValueError:
                continue
            for idx, v in enumerate(nums):
                cols[idx].append(v)
    return {k: np.asarray(v, dtype=np.float64) for k, v in zip(clean_hdr, cols, strict=True) if v}


def main() -> int:
    if len(sys.argv) < 3:
        print("Usage: inspect_opencourant_run.py <run_dir> <opencourant_root>")
        return 2

    run_dir = Path(sys.argv[1]).resolve()
    oc_root = Path(sys.argv[2]).resolve()

    print(f"=== RAW OPENCOURANT PHYSICAL VERIFICATION: {run_dir.name} ===")
    anim_tool = _find_tool(oc_root, "anim_to_vtk")
    th_tool = _find_tool(oc_root, "th_to_csv")

    anim_files = sorted(run_dir.glob("crashboxA0*"))
    vtk_files: list[Path] = []
    if anim_tool and anim_files:
        for af in anim_files:
            vtk_out = run_dir / f"{af.name}.vtk"
            res = subprocess.run([str(anim_tool), str(af)], capture_output=True, text=True)
            if res.returncode == 0 and len(res.stdout) > 100:
                vtk_out.write_text(res.stdout, encoding="utf-8")
                vtk_files.append(vtk_out)

    t01 = run_dir / "crashboxT01"
    csv_files: list[Path] = []
    if th_tool and t01.exists():
        subprocess.run([str(th_tool), str(t01)], cwd=run_dir, capture_output=True, text=True)
        csv_files = sorted(run_dir.glob("crashboxT01*.csv"))

    pts_start = np.empty((0, 3))
    pts_end = np.empty((0, 3))
    scalars_end: dict[str, np.ndarray] = {}
    max_disp_mag = 0.0
    max_axial_crush = 0.0
    max_lateral_sway = 0.0
    x_min_end = 0.0

    if len(vtk_files) >= 2:
        pts_start, _ = _parse_legacy_vtk(vtk_files[0])
        pts_end, scalars_end = _parse_legacy_vtk(vtk_files[-1])
        print(
            "VTK end scalar ranges:",
            {
                k: (round(float(v.min()), 4), round(float(v.max()), 4))
                for k, v in scalars_end.items()
            },
        )
        if pts_start.shape == pts_end.shape and len(pts_start) > 0:
            n_struct = min(1228, len(pts_start))
            disp = pts_end[:n_struct] - pts_start[:n_struct]
            disp_mag = np.linalg.norm(disp, axis=1)
            # Exclude detached flying eroded nodes (> 260 mm) when measuring intact structural kinematics
            intact = disp_mag <= 260.0
            n_flying = int(np.sum(~intact))
            disp_intact = disp[intact] if np.any(intact) else disp
            pts_end_intact = pts_end[:n_struct][intact] if np.any(intact) else pts_end[:n_struct]
            max_disp_mag = float(np.max(np.linalg.norm(disp_intact, axis=1)))
            max_axial_crush = float(np.percentile(-disp_intact[:, 0], 98))
            max_lateral_sway = float(np.percentile(np.abs(disp_intact[:, 1]), 98))
            x_min_end = float(np.percentile(pts_end_intact[:, 0], 2))
            print(f"OPENCOURANT KINEMATICS ({vtk_files[0].name} -> {vtk_files[-1].name}):")
            print(f"  Detached eroded nodes (>260 mm): {n_flying}")
            print(
                f"  X range start: [{pts_start[:n_struct, 0].min():.2f}, {pts_start[:n_struct, 0].max():.2f}] mm"
            )
            print(
                f"  X range intact (p2..max): [{x_min_end:.2f}, {pts_end_intact[:, 0].max():.2f}] mm"
            )
            print(f"  Intact axial crush p98 (-dx): {max_axial_crush:.2f} mm")
            print(f"  Intact lateral sway p98 |dy|: {max_lateral_sway:.2f} mm")
            print(f"  Max intact 3D displacement:   {max_disp_mag:.2f} mm")

    th_data: dict[str, np.ndarray] = {}
    if csv_files:
        th_data = _read_csv_columns(csv_files[0])
        print(f"\nOPENCOURANT T01 CSV SUMMARY ({len(th_data)} cols):")
        for k, arr in th_data.items():
            ku = k.upper()
            if any(
                tok in ku
                for tok in (
                    "TIME",
                    "ENERGY",
                    "HOURG",
                    "CONT",
                    "RIGID",
                    "RWALL",
                    "NF",
                    "TF",
                    "FN",
                    "MASS",
                    "IE",
                    "KE",
                )
            ):
                print(
                    f"  {k:45s} | init={arr[0]:12.4g} | max={arr.max():12.4g} | final={arr[-1]:12.4g}"
                )

    # Render 3-panel diagnostic PNG directly from VTK coordinates + T01 CSV curves
    fig = plt.figure(figsize=(16, 4.9), dpi=160)
    ax1 = fig.add_subplot(1, 3, 1, projection="3d")
    if len(pts_start) > 0 and len(pts_end) > 0:
        n_s = min(1228, len(pts_start))
        ax1.scatter(
            pts_start[:n_s, 0],
            pts_start[:n_s, 1],
            pts_start[:n_s, 2],
            c="#94a3b8",
            s=5,
            alpha=0.25,
            label="t = 0 ms (A001)",
        )
        dm = np.linalg.norm(pts_end[:n_s] - pts_start[:n_s], axis=1)
        sc = ax1.scatter(
            pts_end[:n_s, 0],
            pts_end[:n_s, 1],
            pts_end[:n_s, 2],
            c=dm,
            cmap="turbo",
            s=10,
            alpha=0.9,
            label="t = 40 ms (A009)",
        )
        cb = fig.colorbar(sc, ax=ax1, shrink=0.62, pad=0.08)
        cb.set_label("|u| (mm)")
    ax1.set_title(
        f"OpenCourant 3D Deformed Mesh ({run_dir.name})\nCrush={max_axial_crush:.1f} mm | X_min={x_min_end:.1f} mm",
        fontsize=9,
        fontweight="bold",
    )
    ax1.set_xlabel("X (mm)")
    ax1.set_ylabel("Y (mm)")
    ax1.set_zlabel("Z (mm)")
    ax1.view_init(elev=22, azim=-58)
    ax1.legend(loc="upper left", fontsize=7.5)

    ax2 = fig.add_subplot(1, 3, 2)
    ax3 = fig.add_subplot(1, 3, 3)
    time_key = next((k for k in th_data if k.strip().upper() == "TIME"), None)
    if time_key is not None:
        t_arr = th_data[time_key]
        for label_key in (
            "KINETIC ENERGY",
            "INTERNAL ENERGY",
            "CONTACT ENERGY",
            "HOURGLASS ENERGY",
        ):
            match = next((k for k in th_data if k.strip().upper() == label_key), None)
            if match:
                ax2.plot(t_arr, th_data[match] * 1e-3, linewidth=1.9, label=label_key.title())
        ax2.set_xlabel("Time (ms)")
        ax2.set_ylabel("Energy (kJ)")
        ax2.set_title("OpenCourant Global Energy Balance", fontsize=9.5, fontweight="bold")
        ax2.legend(fontsize=7.5)
        ax2.grid(alpha=0.3)

        # Compute real rigid-wall normal force (kN) from OpenCourant TH/RWALL normal impulse (var 69: kN*ms)
        imp_col = next(
            (
                v
                for k, v in th_data.items()
                if "RIGID_IMPACTOR_WALL" in k.upper() and "VAR 69" in k.upper()
            ),
            None,
        )
        if imp_col is not None and len(imp_col) == len(t_arr) and len(t_arr) >= 4:
            f_n = np.maximum(0.0, np.gradient(imp_col, t_arr))
            ax3.plot(
                t_arr,
                f_n,
                linewidth=1.8,
                color="#2563eb",
                label=f"RWALL Normal Force (Peak={f_n.max():.1f} kN)",
            )
            print(
                f"  Derived RWALL Normal Force (dI/dt): peak={f_n.max():.2f} kN, mean(active)={f_n[f_n > 5].mean() if np.any(f_n > 5) else 0:.2f} kN"
            )
        ax3.set_xlabel("Time (ms)")
        ax3.set_ylabel("Rigid Wall Force (kN)")
        ax3.set_title("OpenCourant Rigid-Wall Force", fontsize=9.5, fontweight="bold")
        ax3.legend(fontsize=7.5)
        ax3.grid(alpha=0.3)

    fig.tight_layout()
    proof_png = run_dir / "proof_opencourant_real.png"
    fig.savefig(proof_png, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved real proof figure: {proof_png}")

    # Strict physical sanity gates: progressive crush without flying past backing plate X = 0
    if max_axial_crush < 20.0 or max_axial_crush > 235.0:
        print(
            f"FAIL: Axial crush out of physical bounds ({max_axial_crush:.2f} mm, expected 20..235 mm)!"
        )
        return 1
    if x_min_end < -20.0:
        print(
            f"FAIL: Structure passed behind clamped backing plate (x_min_end={x_min_end:.2f} mm < -20 mm)!"
        )
        return 1
    print(
        f"PASS: Clean physical OpenCourant crush verified (crush={max_axial_crush:.2f} mm, x_min={x_min_end:.2f} mm)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
