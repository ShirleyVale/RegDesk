# RegDesk

通用数据集回归建模与预处理工具软件设计与实现。Python 桌面软件，使用 PySide6、pandas、scikit-learn 和 Matplotlib。可离线运行。

![验证界面](docs/preview.png)

## 1.0.1 交互调整

- **验证结果**在导入表后即可进入。尚无结果时可点“前往回归建模”。单击自变量名称或复选框即可勾选。运行成功后查看验证指标、系数与重要性、测试明细。切换表或修改数据后要重新运行。
- **数据表**可直接点“按列筛选”，也可在“预处理”中选择“按列筛选”。例如在合并示例中选市场因子，条件选大于，输入 0，应用后得到 127 行。撤销可恢复到 240 行。整行去重不需要指定字段，筛选条件只在筛选操作下显示。
- **探索绘图**会随选项自动重绘。折线默认按 X 升序连接，同值保持原顺序，不重排源数据。可切换为“按原行顺序”。无效 X 会跳过，缺失 Y 会断线。查看市场因子的时间变化时选 Y 为市场因子，点击“按日期查看”。了解规模因子与市场因子的关系时建议使用散点图。
- 运行 17 项自动化测试，包括图形交互、筛选条件、验证结果状态和模型数值检查。程序的离屏自测也会核对筛选、撤销、折线排序和日期切换。

## 在 Windows 上直接运行

在 [Releases](https://github.com/ShirleyVale/RegDesk/releases) 下载 RegDesk-Windows-x64.zip，完整解压后启动 RegDesk/RegDesk.exe。保留相邻的 _internal 文件夹。此版本面向 Windows x64，未签名。导入文件应来自可信来源。普通分析在本地进行，使用链接时会请求该地址。

## 用内置数据做第一次回归

1. 点击“加载金融示例”，选中“组合收益”。顶部应显示 241 行和 1 条重复记录。在“预处理”中删除重复行。
2. 点“合并与连接”。右表选“市场因子”，左右键都用“日期”，选择左连接、1:1。结果为 240 行、4 列、4 个空值。
3. 在“探索绘图”中选择 X 为市场因子、Y 为组合收益率，绘制散点图。还可绘制折线、直方、箱线、类别频数及相关热图。
4. 在“回归建模”中确认因变量为组合收益率，自变量勾选市场因子、规模因子，指定日期为时间列。采用 OLS，测试比例 20%，5 折，种子 42。运行后核对测试 R² 约 0.719，RMSE 约 0.591 个百分点。
5. “导出结果包”会创建带时间戳的文件夹，内含模型配置、测试明细、指标、参数、两张诊断图与记录。处理后的数据用右上角“导出数据”另存。切换表、修改数据或退出会清除当前模型。
6. 要批量预测，先导入训练表及待预测表。回到训练表运行后点“预测其他表”，选择包含相同特征的表。配置可重新读取，需要用同名字段重新训练。

模拟数据由固定种子 2026 生成，日期为模拟工作日。该案例验证同期解释关系。实际预测需要先核对各字段可用的时间。网络演示默认下载 [tips.csv](https://raw.githubusercontent.com/mwaskom/seaborn-data/master/tips.csv)，网络受限时可直接使用内置示例或 examples 目录的两张 CSV 表。

## 从源码启动

建议 Python 3.12 x64。Windows PowerShell 示例

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

macOS 和 Linux 可尝试用 python3.12 建立虚拟环境，改用 .venv/bin/python 启动，并安装中文字体和 Qt 所需系统库。仅在 Windows 上验证过。

## 验证与构建

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe reproduce.py
.\.venv\Scripts\python.exe main.py --self-test tmp/check
.\.venv\Scripts\python.exe -m pip install pyinstaller==6.17.0
.\build.ps1
```

构建会替换 dist/RegDesk 下的旧构建产物。离屏自测会实际接受预处理和连接对话框，调用后台拟合，输出截图和结果包，检查 R²。成功标记为 OK.txt。examples/reference 提供基准输出。reproduce.py 从 CSV 重算单因子与五种双因子模型，正则化强度用 0.01。

## 分析边界

- 输入为内存中的二维表。支持 CSV、TSV、TXT、XLSX 和平面 JSON。在线文件限制 30 MB。CSV 自动推断类型，含前导零的编码建议在 Excel 中保存为文本并核对导入结果。
- 时间列需要唯一且可解析。未指定时使用随机切分。当前不支持面板分组验证。滞后和差分按当前表顺序生成，先排序并确保只含一个序列。
- 至少需要 20 个有效目标。缺失目标删除，自动填补与类别编码在每个训练折内拟合。手工全表统计变换可能泄露测试信息。类别上限为每列 100 类，未知类别按参照组编码。
- OLS 输出满足条件时的 HC3 近似区间。树模型输出特征重要性。训练对象只在内存中，配置文件不包含清洗脚本或拟合权重。
- 本项目包含 AI 辅助生成的代码与文稿，具体见 docs 下的 AI 使用记录。文档含课程署名信息，请保持仓库私有。

## 项目结构

- regdesk/data.py 负责读取、示例、概览及表操作
- regdesk/model.py 负责模型管道、验证与预测
- regdesk/ui.py 和 style.qss 管理窗口、对话框与样式
- regdesk/charts.py 提供探索及诊断绘图
- docs 包含实验报告、答辩演示与 AI 使用记录的可编辑版及 PDF
