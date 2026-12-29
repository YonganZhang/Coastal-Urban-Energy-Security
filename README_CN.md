<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <b>简体中文</b>
</p>

<h1 align="center">Urban spatial structure governs coastal metropolitan energy security under natural hazards: Evidence from Hong Kong and Greater London</h1>

<p align="center">
  <b>面向香港与大伦敦的物理守恒“城市形态—能源电网—道路交通”耦合韧性评估框架</b>
</p>

<p align="center">
  <b>张永安 (Yongan&nbsp;Zhang)</b><sup>1,2,3</sup> &nbsp;·&nbsp;
  <b>蒋雨洁 (Yujie&nbsp;Jiang)</b><sup>1,2</sup> &nbsp;·&nbsp;
  <b>郭志灵 (Zhiling&nbsp;Guo)</b><sup>1,2,*</sup> &nbsp;·&nbsp;
  <b>陈云天 (Yuntian&nbsp;Chen)</b><sup>3,4,*</sup> &nbsp;·&nbsp;
  <b>严晋跃 (Jinyue&nbsp;Yan)</b><sup>1,2,*</sup>
</p>

<p align="center">
  <sup>1</sup>香港理工大学 沿海城市气候韧性全国重点实验室 &amp; 建筑环境及能源工程学系 &nbsp;·&nbsp;
  <sup>2</sup>香港理工大学 国际城市能源纽带中心<br/>
  <sup>3</sup>宁波东方理工大学 浙江省工业智能与数字孪生重点实验室 &nbsp;·&nbsp;
  <sup>4</sup>宁波东方理工大学 宁波数字孪生研究院 &nbsp;·&nbsp;
  <sup>*</sup>通讯作者
</p>

<p align="center">
  <a href="https://yonganzhang.github.io/Coastal-Urban-Energy-Security/"><img src="https://img.shields.io/badge/%E4%BA%A4%E4%BA%92%E5%BC%8F%E5%AE%98%E7%BD%91-%E4%B8%AD%E8%8B%B1%E5%8F%8C%E8%AF%AD-0F766E?style=flat-square&logo=googlechrome&logoColor=white" alt="交互式项目官网"/></a>
  <img src="https://img.shields.io/badge/Journal-Applied_Energy-1D4ED8?style=flat-square" alt="Applied Energy"/>

  <img src="https://img.shields.io/badge/Python-3.10+-2563EB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+"/>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-B91C1C?style=flat-square" alt="MIT License"/></a>
</p>

<p align="center">
  <b>341,625 栋三维建筑</b> &nbsp;·&nbsp; <b>85,427 条 OSM 道路边</b> &nbsp;·&nbsp; <b>51 个行政单元</b> &nbsp;·&nbsp; <b>11 类模型 × 5 项实测基准</b> &nbsp;·&nbsp; <b>2 部 1080p 科研导读影片</b>
</p>

<p align="center">
  <img src="assets/hero_banner.svg" alt="双城城市-能源-交通耦合物理框架动态总览" width="100%"/>
</p>

---

## 本地核验

```bash
python3 -m pip install -r requirements.txt
sha256sum -c SHA256SUMS.txt
python3 src/run_capsule_validation.py
python3 src/run_cuet_minimal_demo.py
python3 -m pytest -q
```

[复现说明](REPRODUCE.md)列出上游仿真依赖与离线核验范围。[S1–S22 数据和脚本索引](README.md#si-verification-map)对应每张补充表。[数据卡](DATA_CARD.md)记录数据来源和使用条款。

[前向算例](src/run_cuet_minimal_demo.py) 只需 NumPy、pandas 和 SciPy，读取冻结气象、道路、馈线轨迹和校准参数，依次计算十站选址、72 小时调度、九部门经济损失和 Eunice 恢复曲线。原始 GIS 重建仍需上游 ZEUS 环境。

## 11 类模型 × 5 项实测基准

香港计数误差是停电超过 24 小时的用户数绝对相对误差。空间排序使用 ROC AUC，最后两列为恢复曲线的逐小时 RMSE。粗体标出 CUET 领先的三项，斜体标出 L5 领先的两项。D1–D3 核验冻结预测和指标。

| 模型 | 香港计数误差 ↓ | 香港 AUC ↑ | 伦敦 AUC ↑ | 大伦敦 RMSE ↓ | UKPN ≥24 h RMSE ↓ |
|---|---:|---:|---:|---:|---:|
| **CUET** | 12.90% | **0.8472** | 0.8148 | **0.0512** | **0.0256** |
| L1 HAZUS | 18.98% | 0.3194 | 0.7685 | 0.3562 | 0.1357 |
| L2 Panteli | 36.70% | 0.7639 | 0.8102 | 0.1088 | 0.1841 |
| L3 Ouyang | 30.92% | 0.8194 | 0.7269 | 0.0750 | 0.3259 |
| L4 Xu | 34.64% | 0.3472 | 0.6759 | 0.0753 | 0.3249 |
| *L5 Nateghi* | *3.85%* | 0.7500 | *0.9722* | 0.0651 | 0.0805 |
| L6 Ma | 34.66% | 0.5000 | 0.7778 | 0.0797 | 0.3298 |
| L7 Reed | 30.25% | 0.2778 | 0.7130 | 0.0678 | 0.1841 |
| D1 HistGradientBoosting | 98.47% | 0.7778 | 0.6759 | 0.0723 | 0.1923 |
| D2 FT-Transformer | 98.67% | 0.5972 | 0.3750 | 0.0831 | 0.2050 |
| D3 GAT / temporal Transformer | 99.93% | 0.7361 | 0.5069 | 0.1604 | 0.2733 |

## 1080p 高清科研导读影片

<p align="center">
  <a href="https://github.com/YonganZhang/Coastal-Urban-Energy-Security/releases/download/v1.0.0/coastal-energy-ep1.mp4">
    <img src="assets/video_preview.gif" alt="1080p 科研导读影片动态预览" width="100%"/>
  </a>
  <br/>
  <sub>
    ▶ <a href="https://github.com/YonganZhang/Coastal-Urban-Energy-Security/releases/download/v1.0.0/coastal-energy-ep1.mp4"><b>上集 · 双城物理断层与三阶段耦合架构（1080p MP4，9 分 27 秒）</b></a>
    &nbsp;·&nbsp;
    ▶ <a href="https://github.com/YonganZhang/Coastal-Urban-Energy-Security/releases/download/v1.0.0/coastal-energy-ep2.mp4"><b>下集 · 十一模型实测基准验证与 51 单元归因（1080p MP4，22 分 18 秒）</b></a>
    &nbsp;·&nbsp;
    🌐 <a href="https://yonganzhang.github.io/Coastal-Urban-Energy-Security/"><b>打开中英双语交互官网</b></a>
  </sub>
</p>

## BibTeX

```bibtex
@article{zhang2026coastal,
  title   = {Urban spatial structure governs coastal metropolitan energy security under natural hazards: Evidence from Hong Kong and Greater London},
  author  = {Zhang, Yongan and Jiang, Yujie and Guo, Zhiling and Chen, Yuntian and Yan, Jinyue},
  journal = {Applied Energy},
  year    = {2026}
}
```
