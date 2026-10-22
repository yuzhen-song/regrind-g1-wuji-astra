"""Read-only queries of cooked PhysX shapes; no stepping or object changes."""
from dataclasses import asdict
import numpy as np
from scipy.ndimage import distance_transform_edt
from astra_scissors_eval import load_scissors_meshes, extract_ring_aperture, _rotation


def probe_rings(scissors):
    import carb
    from omni.physx import get_physx_scene_query_interface
    query = get_physx_scene_query_interface()
    positions = scissors.data.body_link_pos_w[0].cpu().numpy()
    quaternions = scissors.data.body_link_quat_w[0].cpu().numpy()
    rings, reports = [], []
    for name, (vertices, triangles) in load_scissors_meshes().items():
        ring = extract_ring_aperture(name, vertices, triangles)
        index = scissors.body_names.index(name)
        pos, rot = positions[index], _rotation(quaternions[index])
        radius = ring.resolution_m * np.sqrt(2) / 2 + .00005
        z0, z1 = ring.z_min_m - .01, ring.z_max_m + .01

        def sweep(xy):
            origin = pos + rot @ np.r_[xy, z0]
            hits = []
            def report(hit):
                body = str(hit.rigid_body)
                # Restrict calibration to this rigid link. The other blade is
                # articulated and changes relative position during the task.
                if body.startswith('/World/Scissors/') and body.split('/')[-1] == name:
                    hits.append(body)
                return True
            query.sweep_sphere_all(float(radius), carb.Float3(*map(float, origin)),
                carb.Float3(*map(float, rot[:, 2])), float(z1-z0), report, True)
            return hits

        # Positive controls on visual surface samples catch missing/disabled
        # queries and incorrect link transforms before accepting free space.
        controls = [vertices[tri].mean(axis=0)[:2] for tri in triangles[::max(1,len(triangles)//32)]]
        solid_hits = sum(bool(sweep(xy)) for xy in controls)
        if not solid_hits:
            raise RuntimeError(f'No positive cooked-shape sweep control for {name}')
        physical_free = np.zeros_like(ring.free_cells)
        for y, x in np.argwhere(ring.free_cells):
            xy = ring.origin_xy + np.array([x, y]) * ring.resolution_m
            physical_free[y, x] = not sweep(xy)
        visual_cells = int(ring.free_cells.sum())
        ring.free_cells = physical_free
        clearance = distance_transform_edt(physical_free) * ring.resolution_m
        y, x = np.unravel_index(np.argmax(clearance), clearance.shape)
        ring.verified = bool(clearance[y,x] >= .004 + 2*ring.resolution_m)
        ring.source = 'cooked_PhysX_sphere_sweeps_full_thickness_with_positive_controls'
        center = np.r_[ring.origin_xy + np.array([x,y])*ring.resolution_m, (ring.z_min_m+ring.z_max_m)/2]
        reports.append(dict(body=name, visual_free_cells=visual_cells,
            cooked_free_cells=int(physical_free.sum()), positive_control_hits=solid_hits,
            max_clearance_m=float(clearance[y,x]), verified=ring.verified,
            center_local_m=center.tolist(), center_world_m=(pos+rot@center).tolist(),
            normal_world=rot[:,2].tolist(), swept_cell_radius_m=float(radius)))
        data = asdict(ring)
        data['origin_xy'] = ring.origin_xy.tolist()
        data['free_cells'] = ring.free_cells.tolist()
        rings.append(data)
    return dict(verified=all(r['verified'] for r in reports), rings=reports,
        physics_steps=0, method='Read-only scene queries; same-link solid positive controls; conservative grid cells'), rings
