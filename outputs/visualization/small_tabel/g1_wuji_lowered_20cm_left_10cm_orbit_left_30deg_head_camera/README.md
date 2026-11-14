# G1 + Wuji：全身、头部 RGB 相机和手部近景

打开 `index.html` 查看合成视频与单独的头部视频。
相机版本独立保存，上一版及其他旧版输出均保持原样。

## 画面与动作

- 主体：原全身画面。
- 右上角：随 G1 头部所在躯干运动的 RGB 仿真相机。
- 右下角：原手部近景。
- 三路画面使用同一帧机器人/剪刀状态。
- 单独的 `g1_head_rgb.mp4` 保留完整 1280 × 720 头部画面，方便放大查看。
- 两个视频均为 30 fps、161 帧、约 5.37 秒。
- 本版复用上一版已保存的全部 641 个 IK 状态，状态文件逐字节相同，
  没有重新求解或修改站位、关节动作、桌子及手/剪刀目标。

## 相机设定

相机安装位置和方向参考[宇树官方 G1 29 DOF URDF](https://github.com/unitreerobotics/unitree_ros/blob/master/robots/g1_description/g1_29dof.urdf)
中的 `d435_joint`：相对 `torso_link` 位置为 `(0.0576235, 0.01753, 0.41987)` m，
安装 RPY 为 `(0, 0.8307767239493009, 0)` rad。
现有模型的头部固定在躯干上，因此相机随躯干和头部一起运动。

显示的是 MuJoCo 渲染的仿真 RGB，使用 42° 垂直视场角的针孔相机。
视场角为可视化设定，未做真机内参、畸变或传感器噪声标定。
相机保持固定安装方向，剪刀抬高时可能部分离开视野。

当前仍为全身 IK 运动学回放；没有强化学习、接触动力学或自由站立验证。

## 校验

- 新旧状态文件和 IK 诊断文件逐字节一致。
- 相机以外的模型关节、质量、惯量、几何、网格和变换均与上一版相同。
- 全部 641 个状态校验相机固定安装关系，录像的 161 个相机位姿
  与相应时间点逐帧一致。
- 合成视频与单独 RGB 视频均完成完整解码校验。
- 既有可视化文件、H5 和场景配置共 73 个文件校验值未变。

## 文件

- `g1_wuji_whole_body_ik.mp4`：三路合成录像。
- `g1_head_rgb.mp4`：独立头部 RGB 录像。
- `preview.png`、`keyframes.jpg`：合成预览与关键帧。
- `head_camera_preview.png`、`head_camera_keyframes.jpg`：头部画面预览与关键帧。
- `g1_wuji_scene.xml`：新增固定头部相机的组合场景。
- `g1_wuji_ik_states.npz`：从上一版原样复制的 120 Hz IK 状态。
- `head_camera_states.npz`：录像帧索引、时间戳和相机世界位姿。
- `head_camera_config.json`：安装变换、视场角、来源及标定状态。
- `report.json`、`ik_diagnostics.json`、`validation.json`：录像信息与校验结果。
- `preserved_inputs_sha256.json`：原有 73 个文件的校验值。
- `hand_scene.xml`：场景组装组件。

## 按已保存动作重新录制

```bash
cd /home/yujia/yuzhen/REGRIND
bash scripts/record_g1_wuji_ik.sh --lower_by 0.20 --base_left_by 0.10 --orbit_left_deg 30 --head_camera --render_saved
```
