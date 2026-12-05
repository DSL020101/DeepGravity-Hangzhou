# DeepGravity杭州出行概率推断

本项目使用DeepGravity在纽约数据上训练得到的模型权重，对杭州区域之间的出行概率进行迁移推断。仓库包含杭州预处理数据、模型定义、训练权重和完整推理Notebook，可逐步查看数据加载、输入构造、模型加载、概率计算及结果导出过程。

本次研究范围包含191个OpenStreetMap街道、乡镇区域。模型为每个起点计算前往191个候选目的地的概率，包含区域内部出行关系，共得到36,481条OD概率记录。对于同一起点，所有目的地的概率之和为1。

## 目录与入口

仓库中的程序和数据位于`DeepGravity-Hangzhou/`子目录。

| 文件或目录 | 内容 |
|---|---|
| [完整推理Notebook](DeepGravity-Hangzhou/notebooks/hangzhou_inference.ipynb) | 按单元格展示杭州推理流程及运行结果 |
| [run_notebook.py](DeepGravity-Hangzhou/run_notebook.py) | 启动Notebook或从头执行全部单元格 |
| [main_hangzhou.py](DeepGravity-Hangzhou/main_hangzhou.py) | 命令行推理入口 |
| [environment.yml](DeepGravity-Hangzhou/environment.yml) | Python、模型及Notebook依赖 |
| [Notebook验证记录](DeepGravity-Hangzhou/docs/notebook_validation.json) | 执行环境、单元格检查及预测摘要 |
| [data/hangzhou_inference/](DeepGravity-Hangzhou/data/hangzhou_inference/) | 杭州特征、人口、区域边界和处理后数据 |
| [模型权重](DeepGravity-Hangzhou/deepgravity/results/model_DG_new_york.pt) | 纽约DeepGravity模型检查点 |
| [DATA_SOURCES.md](DeepGravity-Hangzhou/DATA_SOURCES.md) | 数据来源、区域覆盖情况及预处理约定 |
| [feature_schema.json](DeepGravity-Hangzhou/data/hangzhou_inference/feature_schema.json) | 18维地理特征顺序、类别及计量约定 |
| [data_preparation/](DeepGravity-Hangzhou/data_preparation/) | 原始数据整理与特征提取脚本 |

## 环境安装

推理环境采用Python 3.8.20和PyTorch 1.7.1，默认使用CPU。环境文件固定了配套的MKL和Intel OpenMP版本，并声明Notebook运行依赖。首次安装需要通过Conda和PyPI获取软件包，模型推理读取仓库内的数据和权重。

通过Git获取仓库时，可在`D:\CodexProjects`中执行下面的命令。

```powershell
Set-Location 'D:\CodexProjects'
git clone https://github.com/DSL020101/DeepGravity-Hangzhou.git
```

以下命令适用于已配置Conda的Windows PowerShell。以仓库保存在`D:\CodexProjects\DeepGravity-Hangzhou`为例，环境和软件包缓存均放在D盘。

```powershell
Set-Location 'D:\CodexProjects\DeepGravity-Hangzhou'

$cacheRoot = 'D:\CodexProjects\.cache\deepgravity-hangzhou'
New-Item -ItemType Directory -Force -Path "$cacheRoot\tmp", "$cacheRoot\pip", "$cacheRoot\conda-pkgs" | Out-Null
$env:TEMP = "$cacheRoot\tmp"
$env:TMP = "$cacheRoot\tmp"
$env:PIP_CACHE_DIR = "$cacheRoot\pip"
$env:CONDA_PKGS_DIRS = "$cacheRoot\conda-pkgs"
$env:CONDA_CHANNEL_PRIORITY = 'flexible'

conda env create --solver classic --prefix 'D:\CodexProjects\.envs\deepgravity-hangzhou' -f '.\DeepGravity-Hangzhou\environment.yml'
conda activate 'D:\CodexProjects\.envs\deepgravity-hangzhou'
```

## 运行Notebook

激活环境后，在仓库根目录执行下面的命令。

```powershell
python '.\DeepGravity-Hangzhou\run_notebook.py'
```

启动程序使用当前Python解释器，并将Jupyter、IPython及绘图相关的运行文件放在项目内的`.runtime/`目录。在Notebook中选择“重启内核并运行全部单元格”，即可重新生成本次预测。

也可以直接在命令行执行全部单元格。

```powershell
python '.\DeepGravity-Hangzhou\run_notebook.py' --execute
```

Notebook依次完成以下步骤。

1. 导入依赖，显示Python、PyTorch版本及运行设备。
2. 加载杭州地理特征、人口和质心，查看区域数量及数据样例。
3. 构造起点、目的地和距离组成的模型输入。
4. 创建DeepGravity网络，加载纽约训练权重。
5. 计算全部起点与目的地之间的出行概率。
6. 显示预测结果，检查概率范围与归一化情况，导出CSV和运行摘要。

Notebook生成的结果保存在`DeepGravity-Hangzhou/outputs/notebook/`中。执行后的Notebook保留单元格输出，可在GitHub中直接查看。

## 运行Python脚本

同一环境中也可以使用脚本完成推理。

```powershell
python '.\DeepGravity-Hangzhou\main_hangzhou.py'
```

默认结果保存为以下文件。

- `DeepGravity-Hangzhou/data/hangzhou_inference/predicted_probabilities_DG_new_york_transfer_main.csv`
- `DeepGravity-Hangzhou/data/hangzhou_inference/predicted_probabilities_DG_new_york_transfer_main.summary.json`

指定其他输出位置时，可使用`--output`参数。

```powershell
python '.\DeepGravity-Hangzhou\main_hangzhou.py' --output '.\DeepGravity-Hangzhou\outputs\hangzhou_probabilities.csv'
```

在PyCharm中运行时，将解释器设为上述D盘环境，打开`DeepGravity-Hangzhou/main_hangzhou.py`后直接运行即可。

## 输入数据与结果含义

每个区域具有18维OSM地理特征，涵盖土地利用、道路和功能设施。模型将起点的18维特征与`log(pop)`、目的地的18维特征与`log(pop)`以及区域间距离拼接，形成39维输入。特征的具体顺序和计量约定见`feature_schema.json`。

区域边界取自OSM的`admin_level=8`行政区划，191个区域的并集约覆盖杭州行政边界的99.128%。人口采用WorldPop 2020年1 km分辨率人口产品的区域汇总估计。来源与覆盖统计见[数据说明](DeepGravity-Hangzhou/DATA_SOURCES.md)。

预测CSV中的主要字段如下。

| 字段 | 含义 |
|---|---|
| `origin`、`origin_name`、`origin_district` | 起点编号、名称和所属区县 |
| `destination`、`destination_name`、`destination_district` | 目的地编号、名称和所属区县 |
| `probability` | 给定起点后，前往该目的地的预测概率 |
| `rank_within_origin` | 同一起点下按概率降序排列的名次 |

当前发布内容用于纽约模型向杭州的概率迁移推断。杭州真实OD观测尚未纳入，预测精度仍需结合真实出行数据验证。`processed/flows_oa.csv.zip`中的自环记录用于向原始加载函数传入WorldPop人口值，`processed/od2flow.pkl`保留为空。

## 数据重建

仓库提供的数据已完成整理，可直接用于上述推理流程。`data_preparation/`记录原始OSM提取、人口获取和特征整理的方法。从原始资料重建数据时，需要准备浙江OSM PBF，并配置PyOsmium和Shapely 2等重建依赖。相关来源及环境说明见[DATA_SOURCES.md](DeepGravity-Hangzhou/DATA_SOURCES.md)。

## 参考资料

DeepGravity模型与论文来自Simini等人的工作。原始代码、论文及引用信息可通过以下链接查看。[DeepGravity原始仓库](https://github.com/scikit-mobility/DeepGravity) · [A Deep Gravity model for mobility flows generation](https://www.nature.com/articles/s41467-021-26752-4) · [引用信息](DeepGravity-Hangzhou/CITATION.cff)

杭州区域与地理特征来自OpenStreetMap，人口估计来自WorldPop。[OpenStreetMap](https://www.openstreetmap.org/) · [WorldPop API](https://api.worldpop.org/v2/)
