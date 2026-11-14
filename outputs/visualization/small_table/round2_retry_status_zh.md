# 第二轮重试状态

本次重试在 GPU 资源检查阶段退出（退出码 75），没有启动仿真、渲染或 API 请求。第二轮尚未完成，尚未生成第二轮视频；也没有后台排队任务。

最后一次检查：

| GPU | 利用率 | 温度 | 空闲显存 |
| --- | ---: | ---: | ---: |
| 0 | 86% | 84°C | 91018 MiB |
| 1 | 90% | 65°C | 93291 MiB |

启动条件：空闲显存至少 16384 MiB、利用率不高于 50%、温度低于 78°C，间隔 10 秒连续两次满足；每次新渲染前再检查。未满足时不启动资源任务，也不修改其他人的进程。

已经完成的准备：

- 将旧接触报告接口 CreatePhysxContactReportThresholdAttr 改为当前版本的 CreateThresholdAttr。修复尚待真实 Isaac 启动验证。
- 增加实际 PhysX 碰撞形状的只读穿孔探测；校验通过后才进入 GPT 闭环。该探测尚待实际运行验证。
- 保留首轮记录和原始 motion，校验首轮物理记录的哈希，第二轮复用首轮分析。
- 本轮上限：16 次 API 调用、12 美元、1200 秒墙钟时间、20 秒物理运动。启动失败的旧尝试为 0 次 API、0 步物理。
- 增加实际状态和 GPT 接收、返回理由、决策、检查拒绝、执行及反馈的时间轴。
- 准备三视角视频生成器：整体 G1 + Wuji、头部、固定手部近景；另附 MP4 中文字幕轨、SRT/VTT 和显示完整中文理由及回执的 HTML 播放页。API 等待压缩并标注真实耗时，物理运动原速。视频生成器尚待实际渲染验证。
- 37 项现有 CPU 测试通过；视频时间轴的等待计时、物理时长、连续性检查通过。没有把这些 CPU 检查当成物理抓取成功。

已授权范围内的重试入口（只有资源检查通过才执行）：

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B scripts/astra_round2_retry.py --config configs/astra_closed_loop_round2_retry1.json --allow-execution
```

该入口会选择满足检查的显卡，关闭多 GPU，使用 Isaac CPU 物理和 MuJoCo EGL 实测状态渲染。完成或记录到失败的物理尝试后，资源允许时自动生成视频；不会把目标回放标成物理成功。
