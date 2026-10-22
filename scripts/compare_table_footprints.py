"""Compare original/current tabletop footprints using identical poses and camera."""

from pathlib import Path

from render_wuji_video import ROOT, load_poses, make_model, set_pose, imageio, mujoco, np
from PIL import Image, ImageDraw, ImageFont


def main():
    poses = load_poses(ROOT / "data/retargeted_traj/wujihand/scissors/retargeted_120fps.h5")
    font_path = Path(imageio.__file__).parents[1] / "matplotlib/mpl-data/fonts/ttf/DejaVuSans.ttf"
    font = ImageFont.truetype(str(font_path), 22)
    output = Image.new("RGB", (1280, 640))
    cases = (
        ("Original: 70 x 70 cm", np.array([.7, .7, .4]), np.array([0, 0, .752])),
        ("Current: 35 x 35 cm", poses["table_size_m"], poses["table_pos_m"]),
    )
    for panel, (title, size, position) in enumerate(cases):
        model = make_model(poses["object_scale"], 640, 640, size, position)
        data = mujoco.MjData(model)
        set_pose(model, data, poses, 0)
        camera = mujoco.MjvCamera()
        camera.lookat[:] = (.08, -.08, .952)
        camera.distance, camera.azimuth, camera.elevation = 1.4, 90, -90
        options = mujoco.MjvOption()
        options.geomgroup[3] = 0
        with mujoco.Renderer(model, height=640, width=640) as renderer:
            renderer.update_scene(data, camera=camera, scene_option=options)
            frame = Image.fromarray(renderer.render())
        draw = ImageDraw.Draw(frame)
        draw.rectangle((0, 0, 640, 82), fill=(18, 24, 31))
        draw.text((18, 12), title, font=font, fill=(240, 242, 247))
        draw.text((18, 45), "Same camera, hand/object poses and thickness", font=font, fill=(176, 209, 233))
        output.paste(frame, (panel * 640, 0))
    target = ROOT / "outputs/visualization/small_table/table_footprint_comparison.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    output.save(target)
    print(target)


if __name__ == "__main__":
    main()
