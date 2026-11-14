# G1 + Wuji 手：全身 IK 回放

打开 `index.html`，或直接播放 `g1_wuji_whole_body_ik.mp4`。
视频为 1280 × 720、30 fps、约 5.37 秒，包含全身画面和手部近景。

这是用户选定的运动学回放阶段。没有运行强化学习，也没有验证重力下
的自由站立、接触动力学或物理抓取成功。剪刀继续按项目原始参考轨迹显示。

## 模型和轨迹

- G1 使用[宇树官方 29 DOF 模型](https://github.com/unitreerobotics/unitree_mujoco/blob/1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d/unitree_robots/g1/g1_29dof.xml)。
  下载保存在 `REGRIND/vendor/unitree_mujoco/`。
- Wuji 右手固定连接在 `right_wrist_yaw_link` 下，移除 G1 原右手橡胶外形，
  保留左侧原手。安装变换为沿右腕 +X 平移 35 mm，再绕 Z 旋转 180°，
  使 Wuji 掌部沿右腕末端方向伸出。这是可视化安装设定，未做硬件标定。
- 控制变量为浮动骨盆的 6 个自由度和 G1 的 29 个关节，包含腿、腰和双臂。
- IK 跟踪原参考手腕的三维位置和方向，同时约束双脚位姿、重心投影和身体姿态。
- Wuji 的 20 个手指关节逐帧复制原 H5 数据；手腕目标、剪刀姿态和时间采样
  也来自 `data/retargeted_traj/wujihand/scissors/retargeted_120fps.h5`，未重写轨迹。
- 桌子仍为 35 × 35 × 40 cm，桌面高 0.952 m，中心为 `(0.16, -0.16, 0.752)` m。
- 仅新增 G1 的站立地面参照和全身录制镜头；原场景配置及旧视频保持原样。

## 校验结果

- 原有桌子配置、H5 轨迹及旧可视化文件，共 23 个文件的 SHA-256 校验值未变。
- 全部 641 个原始时间点求解；录像采样为 161 帧。
- 手指关节相对参考的最大误差为 0。
- 手腕位置最大误差约 0.0106 mm，方向最大误差约 0.00137°。
- 双脚位置最大漂移约 0.000788 mm，重心投影最大误差约 0.208 mm。
- G1 29 个关节均在官方模型的关节范围内，腿、腰和右臂都参与运动。

这些误差是运动学数值跟踪结果，不代表实际机器人精度或动力学稳定性。
原轨迹最初两帧手腕转动约 9.87°，回放保留了这一原始变化。

## 文件

- `g1_wuji_whole_body_ik.mp4`：全身 IK 视频。
- `g1_wuji_scene.xml`：G1 + Wuji + 原桌子/剪刀的组合 MJCF 场景。
- `g1_wuji_ik_states.npz`：120 Hz 的完整关节状态和逐帧误差。
- `report.json`：视频、模型来源和跟踪结果。
- `ik_diagnostics.json`：误差和各 G1 关节运动幅度。
- `preview.png`、`keyframes.jpg`：首帧预览和关键帧拼图。
- `preserved_inputs_sha256.json`：原有文件的校验值。
- `hand_scene.xml`：组装使用的手和物体场景组件。

## 重新生成

```bash
cd /home/yujia/yuzhen/REGRIND
bash scripts/record_g1_wuji_ik.sh
```

只渲染已求解的轨迹：

```bash
bash scripts/record_g1_wuji_ik.sh --render_saved
```

只求解，不录制：

```bash
bash scripts/record_g1_wuji_ik.sh --solve_only
```
