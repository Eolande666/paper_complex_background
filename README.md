# 事件相机相关：事件表征与无人机检测实验

本项目主要从 RGB 视频的三帧差分生成正负极性事件表征，再结合事件区域与 YOLO/RT-DETR 检测进行对比；这里的事件图是由帧图像计算得到，并非直接读取事件传感器原始数据。


## 处理流程

RGB 视频 → 三帧差分 → 正负极性事件表征 → 运动候选区域 → 目标检测与结果对比。

- **输入**：视频；检测和评估实验还需模型权重及对应标注。
- **输出**：差分掩码、事件可视化、检测视频和评价结果，具体以所选脚本为准。
- **建议入口**：先运行 `main.py` 检查基础事件表征，再配置 ROI 检测实验。

关联项目：[YOLO 检测](https://github.com/Eolande666/yolo) · [泊松融合数据生成](https://github.com/Eolande666/poisson_image_editing) · [MOG2 背景建模](https://github.com/Eolande666/MOG2)

## 基础运行

```bash
python -m pip install -r requirements.txt
python main.py --video /path/to/video.avi --output-dir output/three_frame_diff
```

`main.py` 输出三帧差分掩码、黑底正负事件图及 RGB 叠加视频。

## 代码导航

| 文件 | 用途 |
| --- | --- |
| `motion_event_variants.py` | 运动与事件表征方法 |
| `event_consistency.py` | 事件一致性处理 |
| `event_roi_yolo_compare.py` | 单个事件 ROI 检测对比 |
| `event_multi_roi_yolo_compare.py` | 多事件 ROI 检测对比 |
| `detect_precomputed_motion_rois.py` | 预计算运动区域检测 |
| `evaluate_*.py` | 视频、小目标及 ROI 检测评价 |
| `render_*.py`、`make_*.py`、`build_*.py` | 实验可视化与论文图表 |
| `rtdetr_r18_detector.py` | RT-DETR-R18 推理适配 |

基础依赖支持 `main.py`。检测、评估和绘图另需 `requirements-experiments.txt` 中的包、自备权重、视频及标注。RT-DETR 实验还依赖原工作区 `rtdetr_r18_drone_experiment/rtdetr_pytorch` 的代码及 `rtdetr_r18vd_drone.yml`；部分脚本依赖 TIB-Net、泊松融合项目和论文素材，未打包这些外部资源。运行对应脚本前检查顶部路径与命令行选项。

当前保留实验脚本中的原始绝对路径作为记录，需要按新机器修改。该仓库不含原始视频、权重、人工标注、论文附件或生成产物；未宣称所有实验可在无数据环境下一键复现。
