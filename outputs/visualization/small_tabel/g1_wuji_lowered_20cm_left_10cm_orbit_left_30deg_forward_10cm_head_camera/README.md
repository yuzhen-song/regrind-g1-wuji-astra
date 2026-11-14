# G1 + Wuji：向前靠近 10 厘米，并检查剪刀视野

打开 `index.html`，查看三视角合成视频、单独头部视频和视野检查画面。
上一版与其他旧版均完整保留。

## 调整

- 沿用累计下移 20 cm、自身左移 10 cm、绕剪刀向自身左侧旋转 30° 的设定。
- G1 沿旋转后的自身前方平移 0.10 m，双脚与重心投影目标一起移动。
  然后在新站位回放原手部动作，没有添加步行或视觉反馈控制。
- 对应世界坐标平移为 `(0.0476964, -0.0878923, 0)` m，名义站位变为
  `(0.1245527, 0.3172018)` m。站位朝向保持 -1.0735988 rad。
- 名义站位距剪刀初始位置的水平距离由约 57.88 cm 降至 48.60 cm。
- 重新求解全身 IK，保持手腕、剪刀和手指的原目标动作。
- 桌子尺寸、位置和头部相机的安装位置、朝向及 42° 垂直视场角均沿用上一版。
- 桌面仍高 75.2 cm，桌子仍为 35 × 35 × 40 cm。

这是全身 IK 运动学回放，剪刀按参考轨迹显示。
没有启动强化学习、接触动力学、自由站立验证或视觉反馈控制。

## 视野结果

检查全部 641 个原始轨迹采样点，采样率为 120 Hz。
头部相机的 RGB 录像采样为 30 fps，两份视频均为 161 帧。

| 检查 | 前移之前 | 前移 10 cm 后 |
| --- | ---: | ---: |
| 有足够剪刀可见像素的采样点 | 514 / 641 | 641 / 641 |
| 整把剪刀几何投影均在画面内的采样点 | 409 / 641 | 614 / 641 |

- 前移之后没有整把剪刀消失的时段。
- 约 1.20–1.42 s，剪刀手柄一侧仍部分越出画面右边缘，刀刃仍可见。
  所以本版实现了持续可见，尚未实现整把剪刀全程完整入镜。
- 可见像素使用 640 × 360 的实际分割渲染统计，保留手和身体的遮挡。
  以至少 64 个可见像素作为可见阈值，本版每个采样点至少有 1355 个剪刀像素。
- 整体入画检查投影全部剪刀网格顶点，已经与实际渲染像素边界交叉校验。
  此项检查画面边界，不代表剪刀没有被手局部遮挡。
- 相机仍是未做真机内参标定的仿真针孔相机。
  可见性检查不等同于已经完成识别、位姿估计或视觉闭环抓取。

## IK 和保留检查

- 全部 G1 关节位于模型范围内。
- 手指、手腕/剪刀目标、时间和桌子数据与上一版逐元素相同。
- 双脚目标严格向前平移 10 cm，方向保持一致。
- 手腕位置最大跟踪误差约 0.0134 mm，方向误差约 0.000795°。
- 双脚相对新站位最大位置漂移约 0.000641 mm。
- 原有可视化、H5、场景及相机配置共 91 个文件校验值未变。

## 文件

- `g1_wuji_whole_body_ik.mp4`：全身、头部和手部近景合成视频。
- `g1_head_rgb.mp4`：独立头部 RGB 视频。
- `g1_wuji_scene.xml`、`hand_scene.xml`：组合场景及手部组件。
- `g1_wuji_ik_states.npz`：120 Hz 全身状态及目标。
- `head_camera_states.npz`、`head_camera_config.json`：录像相机位姿及参数。
- `head_visibility.json`、`head_visibility_states.npz`：逐帧像素数量、投影边界和越界时间。
- `head_visibility_comparison.json`：前移前后的视野统计。
- `head_visibility_check.jpg`：初始、最高抬升和越界较明显时的画面；红框表示部分越界。
- `report.json`、`ik_diagnostics.json`、`validation.json`：录像、IK 和验证结果。
- `preserved_inputs_sha256.json`：原有文件的校验值。
- `preview.png`、`keyframes.jpg`、`head_camera_preview.png`、`head_camera_keyframes.jpg`：预览及关键帧。

## 重新生成

```bash
cd /home/yujia/yuzhen/REGRIND
bash scripts/record_g1_wuji_ik.sh --lower_by 0.20 --base_left_by 0.10 --orbit_left_deg 30 --base_forward_by 0.10 --head_camera --solve_only
source scripts/local_env.sh
.venv/bin/python scripts/check_g1_head_visibility.py --folder outputs/visualization/small_tabel/g1_wuji_lowered_20cm_left_10cm_orbit_left_30deg_forward_10cm_head_camera --baseline outputs/visualization/small_tabel/g1_wuji_lowered_20cm_left_10cm_orbit_left_30deg_head_camera
bash scripts/record_g1_wuji_ik.sh --lower_by 0.20 --base_left_by 0.10 --orbit_left_deg 30 --base_forward_by 0.10 --head_camera --render_saved
```
