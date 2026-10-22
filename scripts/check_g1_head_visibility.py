"""Check scissors frustum coverage and rendered visibility at every saved IK sample."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from render_wuji_video import ROOT, local_path
import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def intervals(mask, dt):
    indices = np.flatnonzero(mask)
    groups = np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1)
    return [dict(first_frame=int(g[0]), last_frame=int(g[-1]),
                 start_s=float(g[0] * dt), end_s=float(g[-1] * dt)) for g in groups if len(g)]


def inspect(folder: Path, diagnostics=None, width=640, height=360):
    model = mujoco.MjModel.from_xml_path(str(folder / "g1_wuji_scene.xml"))
    data = mujoco.MjData(model)
    camera = model.camera("g1_head_rgb")
    bodies = [model.body(n).id for n in ("scissors_bottom", "scissors_top")]
    geoms = np.flatnonzero(np.isin(model.geom_bodyid, bodies) &
                          (model.geom_type == mujoco.mjtGeom.mjGEOM_MESH))
    if len(geoms) != 2:
        raise ValueError("Expected the original two scissors meshes")
    vertices = {}
    for geom in geoms:
        mesh = model.geom_dataid[geom]
        start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        vertices[geom] = model.mesh_vert[start:start + count].copy()
    states_path = folder / "g1_wuji_physics_states.npz"
    if not states_path.exists():
        states_path = folder / "g1_wuji_ik_states.npz"
    with np.load(states_path, allow_pickle=False) as saved:
        qpos, dt = saved["qpos"].copy(), float(saved["dt"])
        peak = int(np.argmax(saved["object_pos" if "object_pos" in saved else "object_target_pos"][:, 2]))
    focal = height / (2 * np.tan(np.deg2rad(float(camera.fovy[0])) / 2))
    options = mujoco.MjvOption()
    options.sitegroup[:] = 0
    counts, full, bounds, clipped_extent = [], [], [], []
    with mujoco.Renderer(model, height=height, width=width) as renderer:
        renderer.enable_segmentation_rendering()
        for i, state in enumerate(qpos):
            data.qpos[:] = state
            data.time = i * dt
            mujoco.mj_forward(model, data)
            world = np.concatenate([v @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]
                                    for g, v in vertices.items()])
            optical = (world - data.cam_xpos[camera.id]) @ data.cam_xmat[camera.id].reshape(3, 3)
            depth = -optical[:, 2]
            projected = np.column_stack((width / 2 + focal * optical[:, 0] / depth,
                                         height / 2 - focal * optical[:, 1] / depth))
            lo, hi = projected.min(axis=0), projected.max(axis=0)
            bbox = np.r_[lo, hi]
            in_frame = bool(np.all(depth > model.vis.map.znear * model.stat.extent) and
                            np.all(lo >= 0) and hi[0] < width and hi[1] < height)
            renderer.update_scene(data, camera="g1_head_rgb", scene_option=options)
            segmented = renderer.render()
            mask = np.isin(segmented[:, :, 0], geoms) & (segmented[:, :, 1] == mujoco.mjtObj.mjOBJ_GEOM)
            count = int(mask.sum())
            # Rendered scissors pixels must agree with the projected mesh bounds.
            if count and np.all(depth > 0):
                y, x = np.nonzero(mask)
                if not (x.min() >= lo[0] - 2 and x.max() <= hi[0] + 2 and
                        y.min() >= lo[1] - 2 and y.max() <= hi[1] + 2):
                    raise ValueError(f"Mesh projection disagrees with rendered segmentation at frame {i}")
            counts.append(count)
            full.append(in_frame)
            bounds.append(bbox)
            clipped_extent.append(max(0., -lo[0], -lo[1], hi[0] - width, hi[1] - height))
            if i % 120 == 0:
                print(f"Visibility {folder.name}: {i}/{len(qpos)}, pixels={count}, full={in_frame}", flush=True)
        counts, full, bounds = np.asarray(counts), np.asarray(full), np.asarray(bounds)
        # Pixel presence incorporates actual occlusion by the hand and robot.
        visible = counts >= 64
        report = dict(version=str(folder.relative_to(ROOT)), samples=len(qpos), dt_s=dt,
                      camera="g1_head_rgb", analysis_resolution=[width, height],
                      vertical_fov_deg=float(camera.fovy[0]), visible_pixel_threshold=64,
                      visible_frames=int(visible.sum()), any_scissors_pixels_frames=int((counts > 0).sum()),
                      visible_pixel_count_min=int(counts.min()), visible_pixel_count_mean=float(counts.mean()),
                      all_samples_have_visible_scissors=bool(visible.all()),
                      full_geometry_in_frame_frames=int(full.sum()),
                      all_samples_full_geometry_in_frame=bool(full.all()),
                      missing_visibility_intervals=intervals(~visible, dt),
                      clipped_geometry_intervals=intervals(~full, dt),
                      note="Pixel visibility includes real rendered occlusion. Full geometry checks image bounds; it does not imply no hand occlusion or successful visual pose estimation.")
        if diagnostics:
            np.savez_compressed(diagnostics / "head_visibility_states.npz", frame_indices=np.arange(len(qpos)),
                                timestamps_s=np.arange(len(qpos)) * dt, visible_pixels=counts,
                                full_geometry_in_frame=full, projected_mesh_bbox_px=bounds)
            selected = [0, peak, int(np.argmax(clipped_extent))]
            renderer.disable_segmentation_rendering()
            font_path = Path(imageio.__file__).parents[1] / "matplotlib/mpl-data/fonts/ttf/DejaVuSans.ttf"
            font = ImageFont.truetype(str(font_path), 16)
            sheet = Image.new("RGB", (width * len(selected), height + 48), (18, 24, 31))
            for j, i in enumerate(selected):
                data.qpos[:] = qpos[i]
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera="g1_head_rgb", scene_option=options)
                frame = Image.fromarray(renderer.render())
                draw = ImageDraw.Draw(frame)
                box = bounds[i].copy()
                box[[0, 2]] = np.clip(box[[0, 2]], 0, width - 1)
                box[[1, 3]] = np.clip(box[[1, 3]], 0, height - 1)
                draw.rectangle(box.tolist(), outline=(90, 230, 160) if full[i] else (255, 100, 100), width=2)
                sheet.paste(frame, (j * width, 0))
                draw_sheet = ImageDraw.Draw(sheet)
                draw_sheet.text((j * width + 10, height + 5), f"t={i*dt:.3f}s | visible pixels={counts[i]}", font=font, fill="white")
                draw_sheet.text((j * width + 10, height + 26), f"Whole scissors inside image: {bool(full[i])}", font=font, fill="white")
            sheet.save(diagnostics / "head_visibility_check.jpg", quality=92)
            (diagnostics / "head_visibility.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    folder = local_path(args.folder)
    report = inspect(folder, diagnostics=folder)
    if args.baseline:
        baseline = inspect(local_path(args.baseline))
        comparison = dict(before=baseline, after=report)
        (folder / "head_visibility_comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
