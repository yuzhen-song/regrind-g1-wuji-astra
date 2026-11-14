# G1 + Wuji：原地向右转 20°

打开 `index.html` 可播放全身、头部相机、手部近景合成视频，以及单独的头部 RGB 视频。上一版前移 10 厘米的录像保留在相邻文件夹，页面提供对比链接。

本版在上一版站位基础上，以双脚目标位置的中心为轴，朝机器人自身右侧原地转 20°。转轴世界坐标为 (0.1426398449, 0.2838718414) 米；双脚中心保持不变，间距仍为 0.23701291 米。站位朝向由 -61.5127° 变为 -81.5127°。全身 IK 仍可调整腰部和其他关节来保持原始手腕轨迹，因此躯干实际朝向不被强制锁定为一个角度。

初始腰部 yaw 从上一版的 -16.63° 减小到 -1.48°，初始躯干和双脚朝向更一致。桌子、剪刀、手腕目标、手指动作、采样时间以及相机参数均与上一版一致：桌面高 75.2 厘米，桌子尺寸 35 × 35 × 40 厘米。WuJi 的 20 个手指关节逐帧完全相同。全部 29 个 G1 关节均在模型限位内；最大手腕位置误差约 0.014 毫米，双脚漂移小于 0.001 毫米。

视野检查覆盖全部 641 个轨迹采样点（120 Hz），使用几何投影检查画面边界、分割渲染检查遮挡后的可见像素。剪刀 641/641 帧可见，611/641 帧的完整几何位于画面内，上一版为 614/641。刀尖在约 1.325–1.383 秒、1.450–1.625 秒短暂越过上边缘；右转后并未提高完整入画比例。完整入画也不代表剪刀没有被手指遮挡。

两段录像均为 1280 × 720、30 fps、161 帧，来自同一份已保存 IK 状态。当前阶段为运动学参考轨迹回放，剪刀位姿直接采用参考数据，没有接触动力学、强化学习或视觉反馈控制。

复现命令（在 REGRIND 根目录执行，所有输出均写入本目录）：

```bash
bash scripts/record_g1_wuji_ik.sh --lower_by 0.20 --base_left_by 0.10 --orbit_left_deg 30 --base_forward_by 0.10 --turn_right_deg 20 --head_camera --solve_only
source scripts/local_env.sh
.venv/bin/python -u scripts/check_g1_head_visibility.py --folder outputs/visualization/small_tabel/g1_wuji_lowered_20cm_left_10cm_orbit_left_30deg_forward_10cm_turn_right_20deg_head_camera --baseline outputs/visualization/small_tabel/g1_wuji_lowered_20cm_left_10cm_orbit_left_30deg_forward_10cm_head_camera
bash scripts/record_g1_wuji_ik.sh --lower_by 0.20 --base_left_by 0.10 --orbit_left_deg 30 --base_forward_by 0.10 --turn_right_deg 20 --head_camera --render_saved
```

`report.json` 包含录像与参数信息，`head_visibility_comparison.json` 包含视野对比，`validation.json` 记录旋转、轨迹、关节限位、录像和文件保护检查。`preserved_inputs_sha256.json` 保存 112 个既有文件的哈希，包含旧录像、源轨迹、场景及相机配置。
