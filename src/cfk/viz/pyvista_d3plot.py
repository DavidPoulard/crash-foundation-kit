"""Industrial d3plot / HyperView-style 3D shaded quad4 shell & GIF renderer powered by PyVista (VTK).

Renders solid shaded quad4 shell surfaces with crisp mesh edges, true Z-buffer depth,
clean element erosion deletion (zero flying detached nodes), and looping crash animations.
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont

from cfk.eval.kpis import compute_crash_kpis
from cfk.io.radioss_reader import CrashTrajectory
from cfk.mesh.crashbox_assembly import AssemblyMesh
from cfk.tokenize.connector_graph import TokenizedAssembly

_BG_DARK = "#121826"
_BG_TOP = "#1e293b"
_CANVAS_RGB = (18, 24, 38)
_PANEL_BORDER = (51, 65, 85)
_TEXT_WHITE = (241, 245, 249)
_TEXT_MUTED = (148, 163, 184)


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
        ]
    )
    for fp in candidates:
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _intact_quad_mask(
    mesh: AssemblyMesh,
    deformed_pts: NDArray[np.float64],
    eroded_mask: NDArray[np.bool_] | None = None,
    max_stretch: float = 2.15,
) -> NDArray[np.bool_]:
    """Return boolean mask of intact (non-eroded, non-detached) quad4 shells."""
    q = mesh.quads
    n_e = len(q)
    keep = np.ones(n_e, dtype=np.bool_)
    if eroded_mask is not None and len(eroded_mask) >= n_e:
        keep &= ~eroded_mask[:n_e]

    # Guard against detached eroded fragments whose corner nodes separate unphysically
    p0 = mesh.nodes[q]  # (E, 4, 3)
    p1 = deformed_pts[q]  # (E, 4, 3)
    for a, b in ((0, 1), (1, 2), (2, 3), (3, 0)):
        l0 = np.linalg.norm(p0[:, b] - p0[:, a], axis=1)
        l1 = np.linalg.norm(p1[:, b] - p1[:, a], axis=1)
        keep &= (l1 / np.maximum(l0, 1e-6)) <= max_stretch
    return keep


def _build_shell_polydata(
    pts: NDArray[np.float64],
    quads: NDArray[np.int64],
    point_scalars: NDArray[np.float64] | None = None,
    cell_scalars: NDArray[np.float64] | None = None,
    scalar_name: str = "field",
) -> Any:
    import pyvista as pv

    n_q = len(quads)
    if n_q == 0:
        return pv.PolyData(pts)
    faces = np.hstack([np.full((n_q, 1), 4, dtype=np.int64), quads.astype(np.int64)]).ravel()
    poly = pv.PolyData(pts.astype(np.float64), faces)
    if point_scalars is not None:
        poly.point_data[scalar_name] = point_scalars.astype(np.float64)
    if cell_scalars is not None:
        poly.cell_data[scalar_name] = cell_scalars.astype(np.float64)
    return poly


def _render_colorbar_strip(
    label: str,
    cmap_name: str,
    vmin: float,
    vmax: float,
    width_px: int,
    height_px: int = 86,
) -> Image.Image:
    """Render a crisp dark-themed horizontal CAE fringe colorbar via Matplotlib."""
    dpi = 120
    fig = plt.figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi, facecolor=_BG_DARK)
    ax = fig.add_axes((0.15, 0.58, 0.70, 0.22))
    sm = plt.cm.ScalarMappable(cmap=plt.get_cmap(cmap_name), norm=Normalize(vmin=vmin, vmax=vmax))
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=ax, orientation="horizontal")
    cbar.set_label(label, color="#f1f5f9", fontsize=10, fontweight="bold", labelpad=5)
    cbar.ax.tick_params(colors="#cbd5e1", labelsize=8.5, length=3, pad=2)
    cbar.outline.set_edgecolor("#475569")
    cbar.outline.set_linewidth(0.8)
    buf = BytesIO()
    fig.savefig(buf, format="png", facecolor=_BG_DARK, dpi=dpi)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB").resize((width_px, height_px), Image.Resampling.LANCZOS)


def _save_optimized_gif(frames: list[Image.Image], out_path: Path, frame_ms: int = 120) -> Path:
    """Write a compact, smooth looping GIF with hold on final deformed state."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    durations = [frame_ms] * len(frames)
    if durations:
        durations[0] = 350
        durations[-1] = 1400
    pal_frames = [
        f.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.FLOYDSTEINBERG)
        for f in frames
    ]
    pal_frames[0].save(
        out_path,
        save_all=True,
        append_images=pal_frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    return out_path


def _setup_plotter(width: int, height: int) -> Any:
    import pyvista as pv

    pl = pv.Plotter(off_screen=True, window_size=(width, height))
    pl.set_background(_BG_DARK, top=_BG_TOP)
    pl.enable_anti_aliasing("fxaa")
    return pl


def _default_camera(
    center_y: float = 12.0,
) -> list[tuple[float, float, float]]:
    return [
        (355.0, -295.0 + center_y, 180.0),
        (112.0, center_y, 0.0),
        (0.0, 0.0, 1.0),
    ]


def render_regimes_d3plot_gif(
    mesh: AssemblyMesh,
    trajectories: list[CrashTrajectory],
    out_gif_path: Path,
    panel_size: tuple[int, int] = (560, 360),
) -> Path:
    """Render a 2x2 d3plot-style shaded quad4 shell crash animation (t = 0..35 ms) across 4 regimes."""
    by_reg: dict[str, CrashTrajectory] = {}
    for t in trajectories:
        if t.params.regime not in by_reg:
            by_reg[t.params.regime] = t

    picks = [
        ("id", "Nominal ID — Axial Folding"),
        ("ood_oblique_buckling", "Oblique Impact (16°) — Global Buckling"),
        ("ood_brittle_ahss_fracture", "Brittle UHSS — /FAIL/BIQUAD Erosion"),
        ("ood_stamped_tailor_tempered", "Stamped + Tailor-Tempered (/INISHE)"),
    ]
    selected: list[tuple[str, CrashTrajectory]] = []
    for key, label in picks:
        if key in by_reg:
            selected.append((label, by_reg[key]))
    if not selected:
        raise ValueError("No trajectories available for 3D GIF rendering.")

    pw, ph = panel_size
    header_h = 62
    cbar_h = 86
    pad = 10
    canvas_w = 2 * pw + 3 * pad
    canvas_h = header_h + 2 * ph + 3 * pad + cbar_h

    font_main = _load_font(19, bold=True)
    font_sub = _load_font(13, bold=True)
    font_hud = _load_font(12, bold=False)

    cbar_img = _render_colorbar_strip(
        label="Effective Plastic Strain  εp  (OpenCourant QEPH Shells)",
        cmap_name="turbo",
        vmin=0.0,
        vmax=0.35,
        width_px=canvas_w,
        height_px=cbar_h,
    )

    kpis_list = [compute_crash_kpis(mesh, t) for _, t in selected]
    n_t = min(t.disp_mm.shape[0] for _, t in selected)

    pl = _setup_plotter(pw, ph)
    gif_frames: list[Image.Image] = []

    try:
        for ti in range(n_t):
            canvas = Image.new("RGB", (canvas_w, canvas_h), _CANVAS_RGB)
            draw = ImageDraw.Draw(canvas)
            t_ms = float(selected[0][1].time_anim_ms[ti])
            title = f"OpenCourant Explicit FEA — 4 Crashworthiness Regimes   |   t = {t_ms:4.1f} ms"
            draw.text((pad + 6, 18), title, fill=_TEXT_WHITE, font=font_main)

            for idx, (label, traj) in enumerate(selected):
                row, col = divmod(idx, 2)
                x0 = pad + col * (pw + pad)
                y0 = header_h + pad + row * (ph + pad)

                pts = mesh.nodes + traj.disp_mm[ti]
                eroded_ti = traj.element_eroded[ti] if traj.element_eroded is not None else None
                keep = _intact_quad_mask(mesh, pts, eroded_mask=eroded_ti)
                poly = _build_shell_polydata(
                    pts,
                    mesh.quads[keep],
                    point_scalars=np.clip(traj.plastic_strain[ti], 0.0, 0.35),
                    scalar_name="epsp",
                )

                pl.clear()
                pl.add_mesh(
                    poly,
                    scalars="epsp",
                    cmap="turbo",
                    clim=(0.0, 0.35),
                    show_edges=True,
                    edge_color="#0f172a",
                    line_width=0.45,
                    smooth_shading=False,
                    specular=0.22,
                    diffuse=0.78,
                    ambient=0.24,
                    show_scalar_bar=False,
                )
                center_y = 22.0 if "oblique" in traj.params.regime else 0.0
                pl.camera_position = _default_camera(center_y=center_y)
                img_arr = pl.screenshot(return_img=True)
                panel_im = Image.fromarray(img_arr[:, :, :3])
                canvas.paste(panel_im, (x0, y0))
                draw.rectangle([x0, y0, x0 + pw - 1, y0 + ph - 1], outline=_PANEL_BORDER, width=1)

                # Clean panel HUD overlay
                kpi = kpis_list[idx]
                eroded_now = int(np.sum(~keep))
                eroded_pct = 100.0 * eroded_now / max(mesh.n_elements, 1)
                draw.text((x0 + 12, y0 + 10), label, fill=_TEXT_WHITE, font=font_sub)
                hud = (
                    f"Crush: {kpi.max_intrusion_mm:.1f} mm  |  IE: {kpi.absorbed_energy_kj:.2f} kJ"
                    f"  |  Eroded: {eroded_pct:.1f}%"
                )
                draw.text((x0 + 12, y0 + ph - 24), hud, fill=_TEXT_MUTED, font=font_hud)

            canvas.paste(cbar_img, (0, canvas_h - cbar_h))
            gif_frames.append(canvas)
    finally:
        pl.close()

    return _save_optimized_gif(gif_frames, out_gif_path, frame_ms=130)


def render_fea_vs_surrogate_gif(
    mesh: AssemblyMesh,
    id_pair: tuple[CrashTrajectory, CrashTrajectory],
    ood_pair: tuple[CrashTrajectory, CrashTrajectory],
    out_gif_path: Path,
    panel_size: tuple[int, int] = (580, 400),
) -> Path:
    """Render a 1x2 animated 3D comparison of OpenCourant FEA (ghost shells) vs PyTorch Surrogate."""
    pw, ph = panel_size
    header_h = 62
    cbar_h = 86
    pad = 10
    canvas_w = 2 * pw + 3 * pad
    canvas_h = header_h + ph + 2 * pad + cbar_h

    font_main = _load_font(18, bold=True)
    font_sub = _load_font(13, bold=True)
    font_hud = _load_font(12, bold=False)

    pairs = [
        ("In-Distribution (Axial Folding)", id_pair),
        (f"Out-of-Distribution ({ood_pair[0].params.regime})", ood_pair),
    ]
    n_t = min(id_pair[0].disp_mm.shape[0], ood_pair[0].disp_mm.shape[0])
    vmax_err = 60.0

    cbar_img = _render_colorbar_strip(
        label="Surrogate Nodal Displacement Error  |Δu|  (mm)   [Gray Ghost = OpenCourant FEA]",
        cmap_name="inferno",
        vmin=0.0,
        vmax=vmax_err,
        width_px=canvas_w,
        height_px=cbar_h,
    )

    pl = _setup_plotter(pw, ph)
    gif_frames: list[Image.Image] = []

    try:
        for ti in range(n_t):
            canvas = Image.new("RGB", (canvas_w, canvas_h), _CANVAS_RGB)
            draw = ImageDraw.Draw(canvas)
            t_ms = float(id_pair[0].time_anim_ms[ti])
            title = (
                f"Explicit FEA vs Patch-Connector Transformer Surrogate   |   t = {t_ms:4.1f} ms"
            )
            draw.text((pad + 6, 18), title, fill=_TEXT_WHITE, font=font_main)

            for idx, (label, (ref, pred)) in enumerate(pairs):
                x0 = pad + idx * (pw + pad)
                y0 = header_h + pad

                ref_pts = mesh.nodes + ref.disp_mm[ti]
                pred_pts = mesh.nodes + pred.disp_mm[ti]
                err_mm = np.linalg.norm(pred.disp_mm[ti] - ref.disp_mm[ti], axis=-1)
                eroded_ti = ref.element_eroded[ti] if ref.element_eroded is not None else None
                keep_ref = _intact_quad_mask(mesh, ref_pts, eroded_mask=eroded_ti)
                intact_nodes = (
                    np.unique(mesh.quads[keep_ref].ravel())
                    if np.any(keep_ref)
                    else np.arange(mesh.n_nodes)
                )
                rmse_t = float(np.sqrt(np.mean(err_mm[intact_nodes] ** 2)))
                max_err_t = float(np.max(err_mm[intact_nodes]))
                poly_ref = _build_shell_polydata(ref_pts, mesh.quads[keep_ref])
                poly_pred = _build_shell_polydata(
                    pred_pts,
                    mesh.quads[keep_ref],
                    point_scalars=np.clip(err_mm, 0.0, vmax_err),
                    scalar_name="err_mm",
                )

                pl.clear()
                # Reference OpenCourant FEA as crisp translucent steel-gray wireframe/shell
                pl.add_mesh(
                    poly_ref,
                    color="#94a3b8",
                    opacity=0.28,
                    show_edges=True,
                    edge_color="#cbd5e1",
                    line_width=0.4,
                    show_scalar_bar=False,
                )
                # Surrogate solid shaded shells colored by nodal displacement error
                pl.add_mesh(
                    poly_pred,
                    scalars="err_mm",
                    cmap="inferno",
                    clim=(0.0, vmax_err),
                    show_edges=True,
                    edge_color="#0f172a",
                    line_width=0.45,
                    specular=0.2,
                    diffuse=0.8,
                    ambient=0.25,
                    show_scalar_bar=False,
                )
                center_y = 22.0 if "oblique" in ref.params.regime else 0.0
                pl.camera_position = _default_camera(center_y=center_y)
                img_arr = pl.screenshot(return_img=True)
                canvas.paste(Image.fromarray(img_arr[:, :, :3]), (x0, y0))
                draw.rectangle([x0, y0, x0 + pw - 1, y0 + ph - 1], outline=_PANEL_BORDER, width=1)

                draw.text((x0 + 12, y0 + 10), label, fill=_TEXT_WHITE, font=font_sub)
                draw.text(
                    (x0 + 12, y0 + ph - 24),
                    f"Intact Frame RMSE: {rmse_t:5.2f} mm  |  Max |Δu|: {max_err_t:5.1f} mm",
                    fill=_TEXT_MUTED,
                    font=font_hud,
                )

            canvas.paste(cbar_img, (0, canvas_h - cbar_h))
            gif_frames.append(canvas)
    finally:
        pl.close()

    return _save_optimized_gif(gif_frames, out_gif_path, frame_ms=130)


def render_geodesic_patches_vtk(
    mesh: AssemblyMesh,
    tokenized: TokenizedAssembly,
    out_png_path: Path,
    size: tuple[int, int] = (1120, 620),
) -> Path:
    """Render solid shaded quad4 shells colored by 51 geodesic patches + 3D connector spheres."""
    import pyvista as pv

    w, h = size
    header_h = 56
    pl = _setup_plotter(w, h)
    try:
        # Assign each quad4 element its majority/first node geodesic patch ID
        elem_patch = tokenized.partition.node_patch_ids[mesh.quads[:, 0]] % 20
        poly = _build_shell_polydata(
            mesh.nodes,
            mesh.quads,
            cell_scalars=elem_patch.astype(np.float64),
            scalar_name="patch_id",
        )
        pl.add_mesh(
            poly,
            scalars="patch_id",
            cmap="tab20",
            clim=(0.0, 19.0),
            show_edges=True,
            edge_color="#0f172a",
            line_width=0.45,
            specular=0.22,
            diffuse=0.78,
            ambient=0.28,
            show_scalar_bar=False,
        )

        # Render 3D connector tokens (flange spotwelds in crimson, mounts in amber)
        for conn in tokenized.connector_tokens:
            is_weld = conn.connector_type == "flange_spotweld"
            sphere = pv.Sphere(radius=3.4 if is_weld else 3.0, center=conn.midpoint_mm)
            pl.add_mesh(
                sphere,
                color="#f43f5e" if is_weld else "#f59e0b",
                specular=0.5,
                smooth_shading=True,
                show_scalar_bar=False,
            )

        pl.camera_position = [(350.0, -280.0, 175.0), (115.0, 0.0, 0.0), (0.0, 0.0, 1.0)]
        img_arr = pl.screenshot(return_img=True)
    finally:
        pl.close()

    out_png_path.parent.mkdir(parents=True, exist_ok=True)
    canvas = Image.new("RGB", (w, h + header_h), _CANVAS_RGB)
    draw = ImageDraw.Draw(canvas)
    font_main = _load_font(18, bold=True)
    font_sub = _load_font(12, bold=False)
    n_welds = sum(1 for c in tokenized.connector_tokens if c.connector_type == "flange_spotweld")
    n_mounts = len(tokenized.connector_tokens) - n_welds
    draw.text(
        (16, 10),
        f"Armadillo-Inspired Tokenization: {mesh.n_elements} Quad4 Shells → {tokenized.partition.n_patches} Geodesic Patches + {len(tokenized.connector_tokens)} Connectors",
        fill=_TEXT_WHITE,
        font=font_main,
    )
    draw.text(
        (16, 34),
        f"Solid Shaded Per-Part Geodesic Patches  |  Crimson Spheres: Flange Spotwelds ({n_welds})  |  Amber Spheres: Structural Mounts ({n_mounts})",
        fill=_TEXT_MUTED,
        font=font_sub,
    )
    canvas.paste(Image.fromarray(img_arr[:, :, :3]), (0, header_h))
    canvas.save(out_png_path)
    return out_png_path


def render_forming_state_vtk(
    mesh: AssemblyMesh,
    ref_trajectories: list[CrashTrajectory],
    out_png_path: Path,
    panel_size: tuple[int, int] = (560, 400),
) -> Path:
    """Render 1x2 solid shaded quad4 shell Forming-to-Crash maps (thinning & tailor-tempered martensite)."""
    stamped = [
        t
        for t in ref_trajectories
        if t.initial_thickness_mm is not None and t.params.forming_thinning_max > 0.05
    ]
    sample = (
        max(
            stamped, key=lambda t: t.params.tailor_tempered_gradient + t.params.forming_thinning_max
        )
        if stamped
        else ref_trajectories[0]
    )

    box_elem_mask = np.isin(mesh.element_part_ids, [1, 2])
    box_quads = mesh.quads[box_elem_mask]
    t_nom = sample.params.box_thickness_mm
    thin_pct = (
        ((sample.initial_thickness_mm - t_nom) / max(t_nom, 1e-6)) * 100.0
        if sample.initial_thickness_mm is not None
        else np.zeros(mesh.n_nodes)
    )
    mart_pct = (
        sample.martensite_fraction * 100.0
        if sample.martensite_fraction is not None
        else np.zeros(mesh.n_nodes)
    )
    d0_max = float(np.max(sample.initial_damage)) if sample.initial_damage is not None else 0.0

    pw, ph = panel_size
    header_h = 56
    cbar_h = 84
    pad = 10
    canvas_w = 2 * pw + 3 * pad
    canvas_h = header_h + ph + 2 * pad + cbar_h

    font_main = _load_font(18, bold=True)
    font_sub = _load_font(13, bold=True)

    canvas = Image.new("RGB", (canvas_w, canvas_h), _CANVAS_RGB)
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (pad + 6, 16),
        "Forming-to-Crash Initial State Mapped onto Shell Mesh & Geodesic Patch Tokens (t = 0 ms)",
        fill=_TEXT_WHITE,
        font=font_main,
    )

    pl = _setup_plotter(pw, ph)
    cam = [(320.0, -255.0, 155.0), (120.0, 0.0, 0.0), (0.0, 0.0, 1.0)]
    specs = [
        (
            f"Stamping Thinning (/INISHE/THICK) — Min {float(np.min(thin_pct)):.1f}% | Max D0 = {d0_max:.2f}",
            thin_pct,
            "RdBu",
            -25.0,
            8.0,
            "Thickness Change Δt / t_nom (%)",
        ),
        (
            "Tailor-Tempered Hot Stamping — Soft Front → Martensitic Rear",
            mart_pct,
            "coolwarm",
            0.0,
            100.0,
            "Martensite Phase Fraction (%)",
        ),
    ]
    try:
        for idx, (sub, field, cmap, vmin, vmax, cbar_lbl) in enumerate(specs):
            x0 = pad + idx * (pw + pad)
            y0 = header_h + pad
            poly = _build_shell_polydata(
                mesh.nodes, box_quads, point_scalars=field, scalar_name="val"
            )
            pl.clear()
            pl.add_mesh(
                poly,
                scalars="val",
                cmap=cmap,
                clim=(vmin, vmax),
                show_edges=True,
                edge_color="#0f172a",
                line_width=0.45,
                specular=0.22,
                diffuse=0.78,
                ambient=0.26,
                show_scalar_bar=False,
            )
            pl.camera_position = cam
            img_arr = pl.screenshot(return_img=True)
            canvas.paste(Image.fromarray(img_arr[:, :, :3]), (x0, y0))
            draw.rectangle([x0, y0, x0 + pw - 1, y0 + ph - 1], outline=_PANEL_BORDER, width=1)
            draw.text((x0 + 12, y0 + 10), sub, fill=_TEXT_WHITE, font=font_sub)

            cb_strip = _render_colorbar_strip(cbar_lbl, cmap, vmin, vmax, pw, cbar_h)
            canvas.paste(cb_strip, (x0, canvas_h - cbar_h))
    finally:
        pl.close()

    out_png_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png_path)
    return out_png_path


def render_oblique_v1_vs_v2_gif(
    mesh: AssemblyMesh,
    ref_oblique: CrashTrajectory,
    pred_v1: CrashTrajectory,
    pred_v2: CrashTrajectory,
    out_gif_path: Path,
    panel_size: tuple[int, int] = (580, 400),
) -> Path:
    """Render 1x2 animated d3plot comparison on unseen oblique buckling: V1 Frontal-Only vs V2 Angle-Conditioned."""
    pw, ph = panel_size
    header_h = 62
    cbar_h = 86
    pad = 10
    canvas_w = 2 * pw + 3 * pad
    canvas_h = header_h + ph + 2 * pad + cbar_h

    font_main = _load_font(18, bold=True)
    font_sub = _load_font(13, bold=True)
    font_hud = _load_font(12, bold=False)

    pairs = [
        ("V1: Frontal-Only Pretraining (64 runs) — Escalated", pred_v1),
        ("V2: Angle-Conditioned + Active Learning (+8 oblique runs)", pred_v2),
    ]
    n_t = min(ref_oblique.disp_mm.shape[0], pred_v1.disp_mm.shape[0], pred_v2.disp_mm.shape[0])
    vmax_err = 60.0

    cbar_img = _render_colorbar_strip(
        label="Nodal Displacement Error |Δu| (mm) on Unseen Oblique Impact  [Gray Ghost = OpenCourant FEA]",
        cmap_name="inferno",
        vmin=0.0,
        vmax=vmax_err,
        width_px=canvas_w,
        height_px=cbar_h,
    )

    pl = _setup_plotter(pw, ph)
    gif_frames: list[Image.Image] = []

    try:
        for ti in range(n_t):
            canvas = Image.new("RGB", (canvas_w, canvas_h), _CANVAS_RGB)
            draw = ImageDraw.Draw(canvas)
            t_ms = float(ref_oblique.time_anim_ms[ti])
            ang = ref_oblique.params.impact_angle_deg
            title = f"Closed-Loop Active Learning Fix on Unseen {ang:.1f}° Oblique Impact   |   t = {t_ms:4.1f} ms"
            draw.text((pad + 6, 18), title, fill=_TEXT_WHITE, font=font_main)

            ref_pts = mesh.nodes + ref_oblique.disp_mm[ti]
            eroded_ti = (
                ref_oblique.element_eroded[ti] if ref_oblique.element_eroded is not None else None
            )
            keep_ref = _intact_quad_mask(mesh, ref_pts, eroded_mask=eroded_ti)
            intact_nodes = (
                np.unique(mesh.quads[keep_ref].ravel())
                if np.any(keep_ref)
                else np.arange(mesh.n_nodes)
            )
            poly_ref = _build_shell_polydata(ref_pts, mesh.quads[keep_ref])

            for idx, (label, pred) in enumerate(pairs):
                x0 = pad + idx * (pw + pad)
                y0 = header_h + pad

                pred_pts = mesh.nodes + pred.disp_mm[ti]
                err_mm = np.linalg.norm(pred.disp_mm[ti] - ref_oblique.disp_mm[ti], axis=-1)
                rmse_t = float(np.sqrt(np.mean(err_mm[intact_nodes] ** 2)))
                max_err_t = float(np.max(err_mm[intact_nodes]))
                poly_pred = _build_shell_polydata(
                    pred_pts,
                    mesh.quads[keep_ref],
                    point_scalars=np.clip(err_mm, 0.0, vmax_err),
                    scalar_name="err_mm",
                )

                pl.clear()
                pl.add_mesh(
                    poly_ref,
                    color="#94a3b8",
                    opacity=0.28,
                    show_edges=True,
                    edge_color="#cbd5e1",
                    line_width=0.4,
                    show_scalar_bar=False,
                )
                pl.add_mesh(
                    poly_pred,
                    scalars="err_mm",
                    cmap="inferno",
                    clim=(0.0, vmax_err),
                    show_edges=True,
                    edge_color="#0f172a",
                    line_width=0.45,
                    specular=0.2,
                    diffuse=0.8,
                    ambient=0.25,
                    show_scalar_bar=False,
                )
                pl.camera_position = _default_camera(center_y=22.0)
                img_arr = pl.screenshot(return_img=True)
                canvas.paste(Image.fromarray(img_arr[:, :, :3]), (x0, y0))
                draw.rectangle([x0, y0, x0 + pw - 1, y0 + ph - 1], outline=_PANEL_BORDER, width=1)

                draw.text((x0 + 12, y0 + 10), label, fill=_TEXT_WHITE, font=font_sub)
                draw.text(
                    (x0 + 12, y0 + ph - 24),
                    f"Intact Frame RMSE: {rmse_t:5.2f} mm  |  Max |Δu|: {max_err_t:5.1f} mm",
                    fill=_TEXT_MUTED,
                    font=font_hud,
                )

            canvas.paste(cbar_img, (0, canvas_h - cbar_h))
            gif_frames.append(canvas)
    finally:
        pl.close()

    return _save_optimized_gif(gif_frames, out_gif_path, frame_ms=130)


def render_von_mises_fea_vs_surrogate_vtk(
    mesh: AssemblyMesh,
    ref: CrashTrajectory,
    pred: CrashTrajectory,
    out_png_path: Path,
    panel_size: tuple[int, int] = (420, 340),
) -> Path:
    """Render 1x3 shaded quad4 shell comparison of von Mises stress (MPa): FEA vs Surrogate vs |Error|."""
    pw, ph = panel_size
    header_h = 56
    cbar_h = 84
    pad = 10
    canvas_w = 3 * pw + 4 * pad
    canvas_h = header_h + ph + 2 * pad + cbar_h

    font_main = _load_font(17, bold=True)
    font_sub = _load_font(12, bold=True)

    ti = -1
    ref_pts = mesh.nodes + ref.disp_mm[ti]
    pred_pts = mesh.nodes + pred.disp_mm[ti]
    eroded_ti = ref.element_eroded[ti] if ref.element_eroded is not None else None
    keep = _intact_quad_mask(mesh, ref_pts, eroded_mask=eroded_ti)
    intact_quads = mesh.quads[keep]

    vm_ref = np.clip(ref.von_mises_mpa[ti], 0.0, 600.0)
    vm_pred = np.clip(pred.von_mises_mpa[ti], 0.0, 600.0)
    vm_err = np.abs(pred.von_mises_mpa[ti] - ref.von_mises_mpa[ti])
    intact_nodes = (
        np.unique(intact_quads.ravel()) if len(intact_quads) > 0 else np.arange(mesh.n_nodes)
    )
    mean_vm_err = float(np.mean(vm_err[intact_nodes]))

    canvas = Image.new("RGB", (canvas_w, canvas_h), _CANVAS_RGB)
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (pad + 6, 16),
        f"von Mises Stress Field Comparison ({ref.params.run_id}, t = {float(ref.time_anim_ms[ti]):.1f} ms)  |  Intact MAE = {mean_vm_err:.1f} MPa",
        fill=_TEXT_WHITE,
        font=font_main,
    )

    pl = _setup_plotter(pw, ph)
    cam = _default_camera(center_y=0.0)
    specs = [
        (
            "OpenCourant FEA — von Mises (MPa)",
            ref_pts,
            vm_ref,
            "turbo",
            0.0,
            600.0,
            "von Mises Stress (MPa)",
        ),
        (
            "Armadillo Surrogate — von Mises (MPa)",
            pred_pts,
            vm_pred,
            "turbo",
            0.0,
            600.0,
            "von Mises Stress (MPa)",
        ),
        (
            "Absolute Stress Error |Δσ_vM| (MPa)",
            ref_pts,
            np.clip(vm_err, 0.0, 150.0),
            "inferno",
            0.0,
            150.0,
            "|Δσ_vM| Error (MPa)",
        ),
    ]
    try:
        for idx, (sub, pts, field, cmap, vmin, vmax, cb_lbl) in enumerate(specs):
            x0 = pad + idx * (pw + pad)
            y0 = header_h + pad
            poly = _build_shell_polydata(pts, intact_quads, point_scalars=field, scalar_name="vm")
            pl.clear()
            pl.add_mesh(
                poly,
                scalars="vm",
                cmap=cmap,
                clim=(vmin, vmax),
                show_edges=True,
                edge_color="#0f172a",
                line_width=0.45,
                specular=0.2,
                diffuse=0.8,
                ambient=0.24,
                show_scalar_bar=False,
            )
            pl.camera_position = cam
            img_arr = pl.screenshot(return_img=True)
            canvas.paste(Image.fromarray(img_arr[:, :, :3]), (x0, y0))
            draw.rectangle([x0, y0, x0 + pw - 1, y0 + ph - 1], outline=_PANEL_BORDER, width=1)
            draw.text((x0 + 10, y0 + 10), sub, fill=_TEXT_WHITE, font=font_sub)

            cb_strip = _render_colorbar_strip(cb_lbl, cmap, vmin, vmax, pw, cbar_h)
            canvas.paste(cb_strip, (x0, canvas_h - cbar_h))
    finally:
        pl.close()

    out_png_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png_path)
    return out_png_path
