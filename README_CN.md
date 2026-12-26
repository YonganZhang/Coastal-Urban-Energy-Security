<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <b>简体中文</b>
</p>

<h1 align="center">复合极端气候下城市三维形态与交通可达性主导沿海大都市能源安全</h1>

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
  <a href="#三步极速复现"><img src="https://img.shields.io/badge/%E5%8F%AF%E5%A4%8D%E7%8E%B0%E8%83%B6%E5%9B%8A-Code_Ocean-1F2937?style=flat-square" alt="Code Ocean"/></a>
  <img src="https://img.shields.io/badge/Python-3.10+-2563EB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+"/>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-B91C1C?style=flat-square" alt="MIT License"/></a>
</p>

<p align="center">
  <b>341,625 栋三维建筑</b> &nbsp;·&nbsp; <b>85,427 条 OSM 道路边</b> &nbsp;·&nbsp; <b>51 个行政单元</b> &nbsp;·&nbsp; <b>8 类模型 × 5 项实测基准</b> &nbsp;·&nbsp; <b>2 部 1080p 科研导读影片</b>
</p>

<p align="center">
  <img src="assets/hero_banner.svg" alt="双城城市-能源-交通耦合物理框架动态总览" width="100%"/>
</p>

---

## 核心科学发现与双城对比

| 韧性演化阶段 | 陡峭高密度城市原型 · 香港（18 个行政区） | 平坦河口型城市原型 · 大伦敦（33 个自治市） |
| :--- | :--- | :--- |
| **1. 灾前吸收维度**<br/>*多灾种避险光伏选址* | 保留 **99.37%** 固定预算光伏装机（高层风影保护核心城区屋顶风损仅 `17.51%`，而开阔山地水库均值达 `40.8%`） | 保留 **97.93%** 固定预算光伏装机（泰晤士河口风暴潮使 `80.0%` 沿河主力电力枢纽淹没超 `0.50 m` 阈值） |
| **2. 灾中响应维度**<br/>*72 小时极限保供组合* | 需配置 **8 小时深储能 + *k* = 2 双馈线转供**（连续供电率达 **94%**，4 小时储能仅 `53%`；耦合间接损失 **105.8 亿美元**，`2.42×`） | 配置 **4 小时储能**即可达标（连续供电率 **88%**，`8 小时 + k = 2` 达 `100%`；耦合间接损失 **177.3 亿美元**，`2.10×`） |
| **3. 灾后恢复维度**<br/>*断路锁死阈值与清障* | **10 年重现期**即触发“路断—电停”锁死；动态清障 + *k* = 2 将百年走廊 <i>T</i><sub>95</sub> 从 `86.3 天` 压至 `33.4 天`（**节省 52.9 天**） | **50 年重现期**触发断路锁死；动态清障 + *k* = 2 将走廊 <i>T</i><sub>95</sub> 从 `≥ 90.0 天` 压至 `26.9 天`（**至少节省 63.1 天**） |

- **跨部门失效级联放大效应**：计入九部门动态投入产出级联后，复合风暴间接经济损失放大 **110%–142%**（传统纯电网孤立评估漏算 **52.4%–58.7%** 的耦合损失）；而在全部六大配电运营商辖区内，双馈线切换（*k* = 2）可一致削减 **18.08%–20.59%** 的未服务电能（EENS）。
- **51 单元匹配终点 Shapley 归因**：经 2,000 次自助重采样方差分解（R² = `0.675–0.864`）证实，两类沿海大都市在灾中响应（<i>p</i><sub>int</sub> = `0.0096`）与灾后恢复（<i>p</i><sub>int</sub> = `0.0088`）阶段呈现统计显著的机制分化；经风险筛查的平灾两用分布式光伏效益成本比达 **BCR = 0.95–1.10**。

---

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

---

## 外部风暴实测验证榜单（8 类模型 × 5 项实测基准）

<p align="center">
  <img src="assets/results_animated.svg" alt="十一模型五基准外部风暴实测对比动态图" width="100%"/>
</p>

基于超强台风**“山竹”**（香港天文台 HKO 与香港立法会跨日断电村落官方记录）及温带风暴**“尤妮斯”**（英国电网 UKPN IIS 大伦敦 333 个故障阶段与全网 2,333 个 <i>T</i> ≥ 24 h 长尾阶段）权威实测数据盲测对比。**本文耦合模型在 全部 5/5 项实测基准位居机理工程模型第 1 名**（粗体表示机理模型第 1 名）：

| 模型范式 | 模型类别 | B1 香港 &gt;24h 误差 ↓ | B2a 香港立法会 AUC ↑ | B2b 大伦敦 UKPN AUC ↑ | B3 伦敦 1h RMSE ↓ (<i>T</i><sub>95</sub>) | B3 长尾 RMSE ↓ (<i>T</i><sub>95</sub>) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **CUET (本文耦合模型)** | **物理耦合** | **12.9%** | **0.8472** | **0.8148** | **0.0512 (21 h)** | **0.0256 (93 h)** |
| L1 FEMA HAZUS-MH | 机理基线 | 19.0% | 0.3194 | 0.7685 | 0.3562 (44 h) | 0.1357 (48 h) |
| L2 Panteli &amp; Mancarella | 机理基线 | 36.7% | 0.7639 | 0.8102 | 0.1088 (18 h) | 0.1841 (40 h) |
| L3 Ouyang &amp; Dueñas-Osorio | 机理基线 | 30.9% | 0.8194 | 0.7269 | 0.0750 (12 h) | 0.3259 (295 h) |
| L4 Xu et al. (2025) | 机理基线 | 34.6% | 0.3472 | 0.6759 | 0.0753 (12 h) | 0.3249 (295 h) |
| L6 Ma et al. (微电网光储) | 机理基线 | 34.7% | 0.5000 | 0.7778 | 0.0797 (12 h) | 0.3298 (296 h) |
| L7 Reed et al. (指数恢复) | 机理基线 | 30.3% | 0.2778 | 0.7130 | **0.0678 (16 h)** | 0.1841 (40 h) |
| L5 Nateghi et al. | 统计 / 机器学习 | 3.9% | 0.7500 | 0.9722 | 0.0651 (16 h) | 0.0805 (76 h) |

---

## 三步极速复现

```bash
# 1. 克隆仓库并安装锁定版本的 Python 科学计算依赖
git clone https://github.com/YonganZhang/Coastal-Urban-Energy-Security.git
cd Coastal-Urban-Energy-Security && pip install -r requirements.txt

# 2. 一键运行外部基准验证与 51 单元 Shapley 归因自动化测试套件
PYTHONPATH=src pytest -v tests/test_capsule_validation.py

# 3. 校验全部数据表、图表与代码文件的 SHA-256 加密哈希清单
sha256sum -c SHA256SUMS.txt
```

<details>
<summary><b>仓库目录结构（点击展开）</b></summary>
<br/>

```text
Coastal-Urban-Energy-Security/
├── assets/
│   ├── hero_banner.svg             # 纯 CSS 驱动双城耦合机制动态 SVG 头图（自适应亮暗模式）
│   ├── results_animated.svg        # 纯 CSS 驱动 11 模型实测基准对比动态 SVG
│   ├── video_poster.png            # 1080p 科研影片（上集）高清封面
│   ├── video_poster_ep2.png        # 1080p 科研影片（下集）高清封面
│   └── video_preview.gif           # 可点击跳转 MP4 的高清动态预览图
├── docs/
│   └── index.html                  # 中英双语 + 亮暗双主题交互式项目展示官网
├── figures/                        # 5 张出版级高清论文主图（Fig. 1 – Fig. 5）
├── src/                            # 独立可复现外部基准验证与 Shapley 归因源码
├── tables/                         # 冻结基准评估与 51 单元归因 CSV / JSON 结果表
├── tests/                          # Pytest 自动化核验套件
├── DATA_CARD.md                    # 数据溯源、物理单位与上游许可声明
├── REPRODUCE.md                    # 详细复现说明
├── README.md                       # 英文仓库首页
├── LICENSE                         # MIT 开源许可证
└── SHA256SUMS.txt                  # SHA-256 完整性校验清单
```
</details>

<details open>
<summary><b>论文引用 (BibTeX)</b></summary>
<br/>

```bibtex
@article{zhang2026coastal,
  title   = {Urban morphology and transport accessibility govern coastal metropolitan energy security under compound climate extremes},
  author  = {Zhang, Yongan and Jiang, Yujie and Guo, Zhiling and Chen, Yuntian and Yan, Jinyue},
  journal = {Applied Energy},
  year    = {2026}
}
```
</details>
