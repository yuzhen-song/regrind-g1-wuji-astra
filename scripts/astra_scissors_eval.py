"""CPU-only, fail-closed scoring of physically executed scissors manipulation.

Importing this module does not start a simulator, renderer or API client.  The
caller supplies actual body frames and current, complete contact reports, and
must verify the collision geometry before a successful score is possible.
Quaternions use wxyz, distances metres, angles radians, times simulation seconds.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Mapping
import math
import xml.etree.ElementTree as ET

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_URDF = ROOT / "source/regrind/regrind/assets/scissors/scissors.urdf"


def _local_path(path):
    path = Path(path).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError("Scoring assets must stay inside REGRIND")
    return path


def _rotation(quat):
    q = np.asarray(quat, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or abs(np.linalg.norm(q) - 1) > .02:
        raise ValueError("Invalid wxyz quaternion")
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def _read_obj(path, scale):
    vertices, triangles = [], []
    with _local_path(path).open() as source:
        for line in source:
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "v":
                vertices.append([float(x) for x in parts[1:4]])
            elif parts[0] == "f":
                indices = [int(v.split("/")[0]) for v in parts[1:]]
                indices = [v-1 if v > 0 else len(vertices)+v for v in indices]
                triangles.extend((indices[0], indices[i], indices[i+1])
                                 for i in range(1, len(indices)-1))
    vertices = np.asarray(vertices, dtype=float) * scale
    triangles = np.asarray(triangles, dtype=int)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or len(triangles) == 0:
        raise ValueError("Empty or invalid scissors OBJ")
    if not np.isfinite(vertices).all() or triangles.min() < 0 or triangles.max() >= len(vertices):
        raise ValueError("Invalid scissors OBJ vertices/faces")
    return vertices, triangles


def load_scissors_meshes(urdf_path=DEFAULT_URDF):
    """Return {body: (vertices_m, triangles)} in each URDF link frame."""
    path = _local_path(urdf_path)
    root = ET.parse(path).getroot()
    result = {}
    for name in ("bottom", "top"):
        visual = root.find(f"link[@name='{name}']/visual")
        if visual is None:
            raise ValueError(f"Missing visual mesh for {name}")
        mesh = visual.find("geometry/mesh")
        scale = np.fromstring(mesh.get("scale", "1 1 1"), sep=" ")
        origin = visual.find("origin")
        xyz = np.zeros(3) if origin is None else np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
        rpy = np.zeros(3) if origin is None else np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
        if scale.shape != (3,) or xyz.shape != (3,) or rpy.shape != (3,) or not np.allclose(rpy, 0):
            raise ValueError("Unsupported mesh transform; explicit calibrated geometry required")
        vertices, triangles = _read_obj(path.parent / mesh.get("filename"), scale)
        result[name] = (vertices + xyz, triangles)
    return result


@dataclass
class RingAperture:
    """Conservative free cells in an XY projection of one blade's mesh.

    The projection considers the entire mesh thickness. Finger centre lines must
    span z_min..z_max and remain inside the aperture with a radius margin. This
    validates a visual aperture; it is not proof of the cooked PhysX shape.
    """
    body_name: str
    origin_xy: np.ndarray
    resolution_m: float
    free_cells: np.ndarray
    z_min_m: float
    z_max_m: float
    verified: bool = False
    source: str = "unverified"

    def contains_segment(self, point0, point1, radius_m):
        p0, p1 = np.asarray(point0), np.asarray(point1)
        dz = p1[2] - p0[2]
        if abs(dz) < 1e-9:
            return False
        bounds = ((self.z_min_m-p0[2])/dz, (self.z_max_m-p0[2])/dz)
        low, high = sorted(bounds)
        if low < 0 or high > 1:
            return False
        distance = np.linalg.norm((p1-p0)[:2]) * (high-low)
        count = max(3, int(math.ceil(distance / (self.resolution_m/2))) + 1)
        if count > 2000:
            return False
        # Include every cell touched by a centre-line radius, plus a full-cell
        # diagonal so a partly filled boundary cell cannot grant a false pass.
        radius = radius_m + math.sqrt(2)*self.resolution_m
        width = int(math.ceil(radius/self.resolution_m))
        offsets = [(x, y) for x in range(-width, width+1) for y in range(-width, width+1)
                   if math.hypot(x*self.resolution_m, y*self.resolution_m) <= radius]
        for t in np.linspace(low, high, count):
            xy = p0[:2] + t*(p1[:2]-p0[:2])
            index = np.rint((xy-self.origin_xy)/self.resolution_m).astype(int)
            for dx, dy in offsets:
                x, y = index[0]+dx, index[1]+dy
                if x < 0 or y < 0 or x >= self.free_cells.shape[1] or y >= self.free_cells.shape[0]:
                    return False
                if not self.free_cells[y, x]:
                    return False
        return True


def extract_ring_aperture(name, vertices, triangles, resolution_m=.00075):
    """Find the largest enclosed hole in a planar mesh's triangle projection.

    Grid cells touched by triangle projections are occupied conservatively. A
    four-connected flood fill identifies enclosed free regions. Small screw
    holes are excluded; ambiguous multiple large holes fail closed.
    """
    v = np.asarray(vertices, dtype=float)
    if not .0001 <= resolution_m <= .002:
        raise ValueError("Ring grid resolution out of range")
    span = np.ptp(v, axis=0)
    if span[2] > min(span[:2])*.6:
        raise ValueError("Ring is not sufficiently planar in its local XY frame")
    origin = v[:, :2].min(axis=0) - 3*resolution_m
    size = np.ceil((v[:, :2].max(axis=0)-origin)/resolution_m).astype(int)+4
    if np.prod(size) > 2_000_000:
        raise ValueError("Ring grid exceeds CPU budget")
    occupied = np.zeros((size[1], size[0]), dtype=bool)
    # Projected rasterization with half-cell padding. Degenerate side faces are
    # covered too; their edge cells are marked by the padded barycentric test.
    for tri in v[np.asarray(triangles), :2]:
        lo = np.maximum(0, np.floor((tri.min(axis=0)-origin)/resolution_m-.75).astype(int))
        hi = np.minimum(size-1, np.ceil((tri.max(axis=0)-origin)/resolution_m+.75).astype(int))
        if np.any(hi < lo):
            continue
        x = origin[0]+np.arange(lo[0], hi[0]+1)*resolution_m
        y = origin[1]+np.arange(lo[1], hi[1]+1)*resolution_m
        xx, yy = np.meshgrid(x, y)
        pts = np.stack([xx, yy], axis=-1)
        crosses = []
        for i in range(3):
            edge = tri[(i+1)%3]-tri[i]
            cross = edge[0]*(pts[..., 1]-tri[i, 1])-edge[1]*(pts[..., 0]-tri[i, 0])
            crosses.append((cross, np.linalg.norm(edge)*resolution_m*.75))
        positive = np.ones(xx.shape, dtype=bool)
        negative = positive.copy()
        for cross, pad in crosses:
            positive &= cross >= -pad
            negative &= cross <= pad
        occupied[lo[1]:hi[1]+1, lo[0]:hi[0]+1] |= positive | negative
    visited = occupied.copy()
    holes = []
    height, width = occupied.shape
    for y in range(height):
        for x in range(width):
            if visited[y, x]:
                continue
            visited[y, x] = True
            queue = deque([(x, y)])
            component, boundary = [], False
            while queue:
                cx, cy = queue.popleft()
                component.append((cx, cy))
                boundary |= cx in (0, width-1) or cy in (0, height-1)
                for nx, ny in ((cx-1,cy),(cx+1,cy),(cx,cy-1),(cx,cy+1)):
                    if 0 <= nx < width and 0 <= ny < height and not visited[ny,nx]:
                        visited[ny,nx] = True
                        queue.append((nx,ny))
            if not boundary and len(component)*resolution_m**2 >= 0.00005:
                holes.append(component)
    holes.sort(key=len, reverse=True)
    if not holes or (len(holes) > 1 and len(holes[1]) > .25*len(holes[0])):
        raise ValueError("No unique finger-sized aperture; calibration required")
    free = np.zeros_like(occupied)
    indices = np.asarray(holes[0])
    free[indices[:,1],indices[:,0]] = True
    return RingAperture(name, origin, resolution_m, free, float(v[:,2].min()),
                        float(v[:,2].max()), True, "conservative_visual_mesh_projection")


@dataclass
class EvaluationConfig:
    table_top_z_m: float | None = None
    min_clearance_m: float = .05
    final_hold_s: float = 2.
    required_cycles: int = 2
    open_angle_rad: float = .40
    closed_angle_rad: float = .10
    finger_radius_m: float = .004
    gross_penetration_m: float = .003
    contact_distance_m: float = .001
    min_contact_impulse: float = 1e-9
    max_sample_gap_s: float = .1
    max_hold_translation_m: float = .01
    max_hold_rotation_rad: float = .25
    hand_body: str = "right_palm_link"

    def __post_init__(self):
        numeric = [getattr(self,f.name) for f in fields(self) if f.name != "hand_body"]
        if any(v is not None and (not np.isscalar(v) or not np.isfinite(v)) for v in numeric):
            raise ValueError("Evaluation thresholds must be finite scalars")
        if self.min_clearance_m < .05 or self.final_hold_s < 2 or self.required_cycles < 2:
            raise ValueError("Task requires >=5cm clearance, >=2 cycles and >=2s final hold")
        if self.open_angle_rad <= self.closed_angle_rad or self.finger_radius_m <= 0:
            raise ValueError("Invalid aperture/cycle thresholds")
        if self.gross_penetration_m <= 0 or self.max_sample_gap_s <= 0:
            raise ValueError("Invalid contact/time thresholds")


class ScissorsTaskEvaluator:
    """Call update for every recorded physics sample, including failures.

    Required snapshot keys: time_s, object_body_names/pos/quat,
    robot_body_names/pos/quat, object_joint_pos. Add table_pos_m/table_size_m
    unless table_top_z_m is configured. collision_geometry_verified must be True
    only after checking cooked collision apertures and mesh/link alignment.

    contacts is {available: bool, items: [actor0, actor1, position, normal,
    impulse, separation dicts]}. A raw list is accepted as a complete current
    contact report. None is unavailable. Never pass stale/filtered hand-only
    reports: the evaluator also needs all scissors-to-environment contacts.

    Optional snapshot finger_segments: [{finger: 'right_finger1', point0: [...],
    point1: [...]}], with measured world-space bone centre endpoints. Otherwise
    adjacent right_fingerN_link1..4 frame origins are used conservatively.
    """
    def __init__(self, config=None, ring_calibration=None, mesh_vertices=None):
        self.config = config if isinstance(config, EvaluationConfig) else EvaluationConfig(**(config or {}))
        self.geometry_errors = []
        self.meshes = {}
        self.rings = []
        if mesh_vertices is None:
            try:
                meshes = load_scissors_meshes()
                self.meshes = {k:v[0] for k,v in meshes.items()}
                if ring_calibration is None:
                    for name,(vertices,triangles) in meshes.items():
                        self.rings.append(extract_ring_aperture(name,vertices,triangles))
            except (ValueError, OSError, ET.ParseError) as error:
                self.geometry_errors.append(str(error))
        else:
            self.meshes = {k:np.asarray(v,dtype=float) for k,v in mesh_vertices.items()}
        if ring_calibration is not None:
            self.rings = []
            for ring in ring_calibration:
                if isinstance(ring, RingAperture):
                    self.rings.append(ring)
                    continue
                if not isinstance(ring, dict):
                    raise ValueError("Ring calibration must contain aperture objects")
                parsed = dict(ring)
                parsed["origin_xy"] = np.asarray(parsed["origin_xy"], dtype=float)
                parsed["free_cells"] = np.asarray(parsed["free_cells"], dtype=bool)
                if (parsed["origin_xy"].shape != (2,) or parsed["free_cells"].ndim != 2
                        or not np.isfinite(parsed["origin_xy"]).all()
                        or not np.isfinite(parsed["resolution_m"]) or parsed["resolution_m"] <= 0
                        or not np.isfinite([parsed["z_min_m"], parsed["z_max_m"]]).all()
                        or parsed["z_min_m"] >= parsed["z_max_m"]):
                    raise ValueError("Invalid ring calibration grid/thickness")
                self.rings.append(RingAperture(**parsed))
        self.reset()

    def reset(self):
        self.last_time = None
        self.cycles = 0
        self.cycle_state = "seek_open"
        self.hold_start = None
        self.hold_pose = None
        self.last_result = None

    def _invalidate_progress(self):
        self.cycles = 0
        self.cycle_state = "seek_open"
        self.hold_start = None
        self.hold_pose = None

    @staticmethod
    def _bodies(snapshot, prefix):
        names = list(snapshot[prefix+"_body_names"])
        pos = np.asarray(snapshot[prefix+"_body_pos"],dtype=float)
        quat = np.asarray(snapshot[prefix+"_body_quat"],dtype=float)
        if pos.shape != (len(names),3) or quat.shape != (len(names),4) or not np.isfinite(pos).all():
            raise ValueError("Body-state dimensions or values invalid")
        if len(set(names)) != len(names):
            raise ValueError("Duplicate body names")
        return {str(n):(p,_rotation(q)) for n,p,q in zip(names,pos,quat)}

    @staticmethod
    def _actor_name(actor, object_names, robot_names):
        parts = str(actor).split("/")
        for name in object_names:
            if name in parts or str(actor) == "scissors_"+name:
                return "object",name
        for name in robot_names:
            if name in parts:
                return "robot",name
        return "external",str(actor)

    def _contact_evidence(self, contacts, snapshot, objects, robots):
        if isinstance(contacts, Mapping):
            available = contacts.get("available") is True
            items = contacts.get("items", [])
            available &= contacts.get("complete", True) is True
        else:
            available = isinstance(contacts,(list,tuple))
            items = contacts or []
        available &= snapshot.get("contact_source_available", True) is True
        evidence = {"available": bool(available), "external_support":False,
                    "gross_penetration":False,"malformed":False,"hand_contacts":[],"finger_contacts":{}}
        if not available:
            return evidence
        for c in items:
            try:
                a = self._actor_name(c["actor0"],objects,robots)
                b = self._actor_name(c["actor1"],objects,robots)
                if a[0] != "object" and b[0] != "object":
                    continue
                separation = float(c["separation"])
                impulse = float(np.linalg.norm(np.asarray(c["impulse"],dtype=float)))
                position = np.asarray(c["position"],dtype=float)
                normal = np.asarray(c["normal"],dtype=float)
                if not np.isfinite([separation,impulse]).all() or position.shape != (3,) or normal.shape != (3,):
                    raise ValueError("Bad contact values")
                if not np.isfinite(position).all() or not np.isfinite(normal).all():
                    raise ValueError("Bad contact vectors")
                evidence["gross_penetration"] |= separation < -self.config.gross_penetration_m
                if separation > self.config.contact_distance_m:
                    continue
                if a[0] == "object" and b[0] == "object":
                    continue
                obj,other = (a,b) if a[0] == "object" else (b,a)
                hand = other[0] == "robot" and (other[1].startswith("right_finger") or other[1] in ("right_palm_link","right_hand"))
                if not hand:
                    # Any current external contact is conservatively support.
                    evidence["external_support"] = True
                elif impulse >= self.config.min_contact_impulse:
                    evidence["hand_contacts"].append(other[1])
                    if other[1].startswith("right_finger"):
                        finger = other[1].split("_link")[0]
                        evidence["finger_contacts"].setdefault(obj[1],set()).add(finger)
            except (KeyError,ValueError,TypeError):
                evidence["malformed"] = True
        return evidence

    def _ring_evidence(self, snapshot, objects, robots, contact):
        verified = len(self.rings) == 2 and all(isinstance(r,RingAperture) and r.verified for r in self.rings)
        verified = verified and {r.body_name for r in self.rings} == {"top","bottom"}
        if not verified:
            return False,{},False
        segments = snapshot.get("finger_segments")
        if segments is None:
            segments = []
            for i in range(1,6):
                for j in range(1,4):
                    a,b = f"right_finger{i}_link{j}",f"right_finger{i}_link{j+1}"
                    if a in robots and b in robots:
                        segments.append({"finger":f"right_finger{i}","point0":robots[a][0],"point1":robots[b][0]})
        matches = {}
        for ring in self.rings:
            pos,rot = objects[ring.body_name]
            fingers = set()
            for s in segments:
                finger = str(s["finger"])
                p0,p1 = np.asarray(s["point0"],float),np.asarray(s["point1"],float)
                if p0.shape != (3,) or p1.shape != (3,) or not np.isfinite([p0,p1]).all():
                    raise ValueError("Invalid measured finger segment")
                if finger not in contact["finger_contacts"].get(ring.body_name,set()):
                    continue
                if ring.contains_segment((p0-pos)@rot,(p1-pos)@rot,self.config.finger_radius_m):
                    fingers.add(finger)
            matches[ring.body_name] = sorted(fingers)
        distinct = any(a != b for a in matches["top"] for b in matches["bottom"])
        return distinct,matches,True

    def update(self,snapshot,contacts):
        reasons,diagnostics = [],{}
        try:
            time_s = float(snapshot["time_s"])
            if not np.isfinite(time_s) or time_s < 0:
                raise ValueError("Invalid simulation time")
            if self.last_time is not None and time_s <= self.last_time:
                raise ValueError("Non-increasing simulation time")
            gap = self.last_time is not None and time_s-self.last_time > self.config.max_sample_gap_s+1e-9
            self.last_time = time_s
            if gap:
                reasons.append("observation_gap")
            objects,robots = self._bodies(snapshot,"object"),self._bodies(snapshot,"robot")
            if not {"top","bottom"}.issubset(objects) or not {"top","bottom"}.issubset(self.meshes):
                raise ValueError("Complete scissors geometry/body poses unavailable")
            table_z = self.config.table_top_z_m
            if table_z is None:
                table_z = float(np.asarray(snapshot["table_pos_m"])[2]+np.asarray(snapshot["table_size_m"])[2]/2)
            min_z = math.inf
            for name in ("bottom","top"):
                vertices = self.meshes[name]
                if vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices) or not np.isfinite(vertices).all():
                    raise ValueError("Invalid complete scissors geometry")
                pos,rot = objects[name]
                min_z = min(min_z,float((vertices@rot.T+pos)[:,2].min()))
            clearance = min_z-table_z
            if not np.isfinite(clearance):
                raise ValueError("Invalid table or clearance")
            diagnostics.update(min_object_z_m=min_z,clearance_m=clearance,table_top_z_m=table_z)
            if clearance < self.config.min_clearance_m:
                reasons.append("insufficient_whole_object_clearance")
            contact = self._contact_evidence(contacts,snapshot,objects,robots)
            diagnostics["contact_source_available"] = contact["available"]
            diagnostics["hand_contact_bodies"] = sorted(set(contact["hand_contacts"]))
            for flag,reason in ((not contact["available"],"contacts_unavailable"),
                                (contact["malformed"],"contact_data_invalid"),
                                (contact["external_support"],"external_support"),
                                (contact["gross_penetration"],"gross_penetration"),
                                (not contact["hand_contacts"],"hand_contact_missing")):
                if flag:
                    reasons.append(reason)
            pierced,matches,ring_verified = self._ring_evidence(snapshot,objects,robots,contact)
            diagnostics["ring_finger_matches"] = matches
            if not ring_verified:
                reasons.append("ring_geometry_unverified")
            if snapshot.get("collision_geometry_verified") is not True:
                reasons.append("collision_geometry_unverified")
            if not pierced:
                reasons.append("finger_ring_insertion_unverified")
            angle = np.asarray(snapshot["object_joint_pos"],float)
            if angle.size != 1 or not np.isfinite(angle).all():
                raise ValueError("Expected actual scissors joint angle")
            angle = float(angle.reshape(-1)[0])
            diagnostics["scissors_angle_rad"] = angle
            if reasons:
                self._invalidate_progress()
                phase = "acquire_grasp"
            else:
                if self.cycle_state == "seek_open" and angle >= self.config.open_angle_rad:
                    self.cycle_state = "seek_closed"
                elif self.cycle_state == "seek_closed" and angle <= self.config.closed_angle_rad:
                    self.cycles += 1
                    self.cycle_state = "seek_open"
                phase = "snip" if self.cycles < self.config.required_cycles else "final_hold"
                if self.cycles >= self.config.required_cycles:
                    if self.config.hand_body not in robots:
                        reasons.append("hand_frame_missing")
                        self.hold_start = self.hold_pose = None
                    else:
                        hand_pos,hand_rot = robots[self.config.hand_body]
                        object_pos,object_rot = objects["bottom"]
                        relative = ((object_pos-hand_pos)@hand_rot,hand_rot.T@object_rot)
                        if self.hold_pose is None:
                            self.hold_start,self.hold_pose = time_s,relative
                        else:
                            translation = float(np.linalg.norm(relative[0]-self.hold_pose[0]))
                            rotation = float(np.arccos(np.clip((np.trace(relative[1]@self.hold_pose[1].T)-1)/2,-1,1)))
                            diagnostics.update(hold_translation_m=translation,hold_rotation_rad=rotation)
                            if translation > self.config.max_hold_translation_m or rotation > self.config.max_hold_rotation_rad:
                                self.hold_start,self.hold_pose = time_s,relative
                                reasons.append("hold_pose_unstable")
            hold_s = 0. if self.hold_start is None else time_s-self.hold_start
            success = not reasons and self.cycles >= self.config.required_cycles and hold_s+1e-9 >= self.config.final_hold_s
            diagnostics["hold_duration_s"] = hold_s
            result = dict(success=bool(success),phase="success" if success else phase,
                          completed_cycles=self.cycles,cycle_state=self.cycle_state,reasons=reasons,
                          diagnostics=diagnostics,geometry_errors=self.geometry_errors.copy())
        except (ValueError,KeyError,TypeError,IndexError) as error:
            self._invalidate_progress()
            result = dict(success=False,phase="invalid_observation",completed_cycles=0,
                          cycle_state=self.cycle_state,reasons=["invalid_observation"],
                          diagnostics={**diagnostics,"error":str(error)},geometry_errors=self.geometry_errors.copy())
        result["unsafe"] = any(reason in result["reasons"] for reason in
            ("gross_penetration", "invalid_observation", "contact_data_invalid"))
        self.last_result = result
        return result
