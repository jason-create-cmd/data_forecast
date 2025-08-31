# 数据预测系统 (Data Forecast System)

🎯 **一个基于机器学习的智能数据预测分析平台，支持多种数据格式、自动模型训练和智能预测分析**

## 🌟 核心功能

### 📁 智能数据管理
- **多格式支持**: Excel (.xlsx, .xls)、CSV (.csv) 文件上传
- **多编码兼容**: UTF-8、GBK、GB2312、Latin1 编码自动识别
- **数据预览**: 完整的数据统计信息和可视化展示
- **数据验证**: 自动检测数据质量和格式问题

### 🔍 高级数据分析
- **自动预处理**: 缺失值处理、异常值检测、数据标准化
- **特征工程**: 自动生成交互特征、多项式特征
- **相关性分析**: 热力图展示特征间相关关系
- **统计摘要**: 详细的描述性统计分析

### 🤖 机器学习引擎
- **多算法支持**: 线性回归、随机森林、梯度提升、支持向量回归
- **智能参数调优**: 网格搜索自动优化超参数
- **交叉验证**: 自适应CV折叠数确保模型稳定性
- **模型比较**: 多模型性能对比和推荐

### 📊 丰富可视化
- **交互式图表**: Plotly驱动的动态可视化
- **特征重要性**: 直观展示各特征对预测的贡献度
- **性能指标**: R²、MSE、MAE等多维度评估
- **预测对比**: 实际值vs预测值对比分析

## 🚀 快速开始

### 系统要求

- **Python**: 3.8+ (推荐 3.9+)
- **内存**: 最少 2GB RAM
- **存储**: 最少 500MB 可用空间
- **浏览器**: Chrome、Firefox、Safari、Edge

### 📦 一键安装 (推荐)

使用自动化安装脚本：

```bash
# Linux/Mac
chmod +x setup.sh
./setup.sh

# Windows (手动执行)
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python test_system.py
```

### 🔧 手动安装

1. **克隆项目**
```bash
git clone <repository-url>
cd data_forecast
```

2. **创建虚拟环境**
```bash
# Linux/Mac
python3 -m venv venv
source venv/bin/activate

# Windows
python -m venv venv
venv\Scripts\activate
```

3. **安装依赖**
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

4. **验证安装**
```bash
python test_system.py
```

### 🚀 启动应用

```bash
# 方法1: 使用启动脚本 (推荐)
./start.sh

# 方法2: 直接运行
streamlit run app.py

# 方法3: 后台运行
nohup streamlit run app.py --server.port=8501 --server.headless=true > streamlit.log 2>&1 &
```

访问地址: [http://localhost:8501](http://localhost:8501)

## 📋 使用指南

### 📄 数据准备要求

#### 文件格式支持
- **Excel文件**: .xlsx, .xls
- **CSV文件**: .csv
- **编码格式**: UTF-8、GBK、GB2312、Latin1 (自动识别)

#### 数据规范
- **最小数据量**: 至少 10 行数据
- **列数要求**: 至少 2 列 (1个特征 + 1个目标变量)
- **目标变量**: 最后一列将自动作为预测目标
- **数据类型**: 目标变量必须为数值类型
- **缺失值**: 系统会自动处理缺失值

#### 推荐数据格式示例
```csv
特征1,特征2,特征3,目标变量
25.3,18.7,42.1,156.8
28.1,20.2,45.3,162.4
22.9,16.8,38.7,148.2
```

### 🎯 智能模型推荐

系统会根据数据特征自动推荐最适合的模型：

| 数据特征 | 推荐算法 | 预期性能 |
|----------|----------|----------|
| 小样本量 (<50) | SVR、线性回归 | 稳定性好 |
| 中等样本量 (50-500) | 随机森林、梯度提升 | 平衡性能 |
| 大样本量 (>500) | 梯度提升、随机森林 | 高精度 |
| 线性关系明显 | 线性回归 | 可解释性强 |
| 非线性关系复杂 | 随机森林、梯度提升 | 拟合能力强 |

### 🖥️ 系统界面功能

#### 🏠 首页 - 智能助手
- **模型选择指南**: 基于数据特征的智能推荐
- **使用场景说明**: 不同算法的应用场景介绍
- **快速开始**: 一键式操作指引

#### 📋 数据上传与预览
- **拖拽上传**: 支持文件拖拽上传
- **多编码支持**: 自动识别文件编码
- **数据概览**: 列名、数据类型、缺失值统计
- **数据分布**: 特征分布可视化

#### 🔍 数据分析模块
- **相关性热力图**: 特征间关系可视化
- **统计摘要**: 均值、标准差、分位数等
- **缺失值分析**: 缺失值分布和处理建议
- **异常值检测**: 自动识别数据异常

#### 🤖 模型训练中心
- **算法选择**: 4种主流回归算法
- **参数配置**: 自动化超参数调优
- **训练监控**: 实时显示训练进度
- **性能评估**: 多维度指标展示

#### 📊 结果分析面板
- **特征重要性**: 各特征贡献度排序
- **预测对比**: 实际值vs预测值图表
- **残差分析**: 模型误差分布
- **性能报告**: 详细的模型评估报告

## 🏗️ 项目架构

### 目录结构
```
data_forecast/
├── app.py                    # 🚀 主应用程序 (Streamlit)
├── requirements.txt          # 📦 依赖包列表
├── setup.sh                  # 🔧 自动化安装脚本
├── start.sh                  # 🚀 应用启动脚本
├── test_system.py           # 🧪 系统测试脚本
├── demo.csv                 # 📊 演示数据文件
├── streamlit.log           # 📋 应用日志文件
├── models/                  # 🤖 模型存储目录
├── data/                    # 📁 数据文件目录
├── utils/                   # 🔧 核心工具模块
│   ├── __init__.py
│   ├── data_processor.py    # 📊 数据预处理引擎
│   ├── model_trainer.py     # 🎯 模型训练核心
│   └── predictor.py         # 🔮 预测功能模块
└── tests/                   # 🧪 测试用例目录
```

### 🛠️ 技术栈

#### 核心框架
- **Python 3.8+**: 主要开发语言
- **Streamlit >= 1.28.0**: 现代Web UI框架
- **Pandas >= 2.0.0**: 数据处理和分析
- **NumPy >= 1.24.0**: 高性能数值计算

#### 机器学习
- **Scikit-learn >= 1.3.0**: 机器学习算法库
  - 线性回归 (LinearRegression)
  - 随机森林 (RandomForestRegressor)
  - 梯度提升 (GradientBoostingRegressor)
  - 支持向量回归 (SVR)

#### 可视化引擎
- **Plotly >= 5.15.0**: 交互式图表
- **Seaborn >= 0.12.0**: 统计可视化
- **Matplotlib >= 3.7.0**: 基础绘图库

#### 工具库
- **Joblib >= 1.3.0**: 模型序列化
- **Openpyxl >= 3.1.0**: Excel文件处理
- **xlrd >= 2.0.0**: 旧版Excel支持

### 🎯 系统架构

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   前端界面       │    │   业务逻辑       │    │   数据处理       │
│  Streamlit UI   │◄──►│  Controller     │◄──►│ Data Processor  │
└─────────────────┘    └─────────────────┘    └─────────────────┘
         │                       │                       │
         ▼                       ▼                       ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   可视化展示     │    │   模型管理       │    │   文件处理       │
│ Visualization   │    │ Model Trainer   │    │ File Handler    │
└─────────────────┘    └─────────────────┘    └─────────────────┘
```

## 📊 模型性能评估

### 评估指标体系

#### 核心指标
- **R² 决定系数** (0-1)
  - 衡量模型对数据方差的解释能力
  - 越接近1表示模型拟合效果越好
  - 负值表示模型表现不如直接使用均值

- **MSE 均方误差**
  - 预测值与实际值平方差的平均值
  - 对异常值敏感，数值越小越好
  - 单位：目标变量单位的平方

- **MAE 平均绝对误差**
  - 预测值与实际值绝对差的平均值
  - 直观反映预测误差大小
  - 单位：与目标变量相同

- **交叉验证分数**
  - 自适应折叠数 (2-5折)
  - 评估模型稳定性和泛化能力
  - 标准差反映模型一致性

### 性能基准

| R² 分数 | 性能评级 | 建议操作 |
|---------|----------|----------|
| > 0.9   | 优秀     | 可用于生产环境 |
| 0.7-0.9 | 良好     | 建议进一步优化 |
| 0.5-0.7 | 一般     | 需要特征工程 |
| < 0.5   | 较差     | 重新选择模型或检查数据 |

### 自动优化策略

- **小数据集** (<50样本): 使用简化参数搜索
- **中等数据集** (50-500样本): 标准网格搜索
- **大数据集** (>500样本): 增强参数空间搜索

## 🛠️ 开发者指南

### 🔧 添加新模型

#### 1. 模型配置
在 `utils/model_trainer.py` 的 `model_configs` 字典中添加新模型：

```python
'new_model': {
    'model': NewModelRegressor(random_state=42),
    'params': {
        'param1': [value1, value2],
        'param2': [value3, value4]
    }
}
```

#### 2. 特征重要性支持
确保模型支持特征重要性计算，或在 `_calculate_permutation_importance()` 中添加特殊处理。

#### 3. 界面更新
在 `app.py` 中更新模型选择下拉列表。

### 📊 自定义数据预处理

#### 缺失值处理
```python
def _handle_missing_values(self):
    # 数值列：均值填充
    numeric_cols = self.data.select_dtypes(include=[np.number]).columns
    self.data[numeric_cols] = self.data[numeric_cols].fillna(self.data[numeric_cols].mean())
    
    # 分类列：众数填充
    categorical_cols = self.data.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        self.data[col] = self.data[col].fillna(self.data[col].mode()[0])
```

#### 异常值处理
```python
def _handle_outliers(self):
    numeric_cols = self.data.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        Q1 = self.data[col].quantile(0.25)
        Q3 = self.data[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        self.data[col] = self.data[col].clip(lower_bound, upper_bound)
```

#### 特征工程
```python
def _feature_engineering(self):
    # 添加交互特征
    numeric_cols = self.data.select_dtypes(include=[np.number]).columns
    for i, col1 in enumerate(numeric_cols):
        for col2 in numeric_cols[i+1:]:
            self.data[f'{col1}_{col2}_interaction'] = self.data[col1] * self.data[col2]
    
    # 添加多项式特征
    for col in numeric_cols:
        self.data[f'{col}_squared'] = self.data[col] ** 2
        self.data[f'{col}_cubed'] = self.data[col] ** 3
```

### 🎨 扩展可视化功能

#### 新增图表类型
```python
def create_custom_visualization(data, target_name):
    # 3D散点图
    fig = px.scatter_3d(
        data, 
        x=data.columns[0], 
        y=data.columns[1], 
        z=target_name,
        color=target_name
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # 平行坐标图
    fig = px.parallel_coordinates(
        data, 
        color=target_name,
        dimensions=data.columns[:5].tolist() + [target_name]
    )
    st.plotly_chart(fig, use_container_width=True)
```

#### 自定义主题
```python
def setup_plotly_theme():
    # 设置自定义主题
    custom_theme = {
        'plot_bgcolor': 'rgba(0,0,0,0)',
        'paper_bgcolor': 'rgba(0,0,0,0)',
        'font': {'color': '#2c3e50'},
        'colorscale': 'Viridis'
    }
    return custom_theme
```

## 🧪 测试与质量保证

### 📋 测试套件

#### 运行完整测试
```bash
# 运行所有测试
python test_system.py

# 运行特定测试模块
python -m pytest tests/test_data_processor.py
python -m pytest tests/test_model_trainer.py
```

#### 测试覆盖范围
- ✅ **数据预处理**: 缺失值处理、异常值检测、特征工程
- ✅ **模型训练**: 多算法支持、参数调优、交叉验证
- ✅ **预测功能**: 模型加载、预测生成、结果导出
- ✅ **界面交互**: 文件上传、数据预览、可视化展示
- ✅ **性能测试**: 小数据集、大数据集、边界情况
- ✅ **错误处理**: 异常输入、文件格式、编码问题

### 🔍 调试工具

#### 日志分析
```bash
# 查看应用日志
tail -f streamlit.log

# 过滤错误信息
grep -i error streamlit.log

# 查看性能指标
grep -i performance streamlit.log
```

#### 性能监控
```python
import time
import psutil

def monitor_performance():
    """监控系统性能"""
    cpu_usage = psutil.cpu_percent()
    memory_usage = psutil.virtual_memory().percent
    print(f"CPU使用率: {cpu_usage}%")
    print(f"内存使用率: {memory_usage}%")
```

## 📚 API 参考文档

### 🔄 DataProcessor 类

#### 核心方法
```python
class DataProcessor:
    def __init__(self, data: pd.DataFrame)
    def preprocess_data(self) -> pd.DataFrame
    def get_data_info(self) -> dict
    def validate_data(self) -> bool
```

#### 功能特性
- 自动数据类型检测和转换
- 智能缺失值处理策略
- 异常值检测和处理
- 特征工程自动化

### 🎯 ModelTrainer 类

#### 主要接口
```python
class ModelTrainer:
    def __init__(self, data: pd.DataFrame)
    def train_model(self, model_type: str, test_size: float = 0.2) -> dict
    def compare_models(self, test_size: float = 0.2) -> pd.DataFrame
    def get_feature_importance(self) -> pd.Series
    def save_model(self, filepath: str) -> None
    def load_model(self, filepath: str) -> dict
    def predict(self, X: pd.DataFrame) -> np.ndarray
```

#### 支持的模型类型
- `linear_regression`: 线性回归
- `random_forest`: 随机森林
- `gradient_boosting`: 梯度提升
- `svr`: 支持向量回归

### 🔮 Predictor 类

#### 预测接口
```python
class Predictor:
    def __init__(self, model_data: dict)
    def predict(self, input_data: pd.DataFrame) -> np.ndarray
    def generate_example_data(self, n_samples: int = 5) -> pd.DataFrame
    def analyze_feature_importance(self) -> dict
    def export_predictions(self, predictions: np.ndarray, filepath: str) -> None
```

### 📊 结果数据结构

#### 模型训练结果
```python
{
    'model_type': str,
    'r2_score': float,
    'mse': float,
    'mae': float,
    'cv_mean': float,
    'cv_std': float,
    'best_params': dict,
    'feature_names': List[str],
    'target_name': str,
    'y_test': np.ndarray,
    'y_pred': np.ndarray
}
```

## 🔍 故障排除与优化

### 🚨 常见问题解决方案

#### 1. 文件上传问题
**问题**: 文件读取失败或编码错误
```bash
# 解决方案
# 检查文件格式
file your_data.csv

# 转换文件编码
iconv -f gbk -t utf-8 your_data.csv > your_data_utf8.csv

# 检查文件权限
chmod 644 your_data.csv
```

**系统自动处理**: 支持多种编码格式自动识别

#### 2. 模型训练失败
**错误**: `ValueError: cannot convert string to float`
```python
# 解决方案
# 检查数据类型
data.dtypes

# 转换数据类型
data['column_name'] = pd.to_numeric(data['column_name'], errors='coerce')

# 处理缺失值
data = data.dropna()
```

**错误**: 训练样本不足
```python
# 解决方案：系统自动调整
# 小数据集使用简化参数
# 增加数据量或使用数据增强
```

#### 3. 预测结果异常
**问题**: 预测值范围不合理
```python
# 解决方案
# 检查数据预处理一致性
# 验证特征工程步骤
# 使用交叉验证评估模型稳定性
```

#### 4. 性能问题
**问题**: 训练时间过长
```python
# 优化策略
# 减少网格搜索参数空间
# 使用更简单的模型
# 减少特征工程复杂度
# 增加并行计算 n_jobs=-1
```

### 🔧 性能优化指南

#### 数据层面优化
- **特征选择**: 使用相关性分析选择重要特征
- **降维技术**: PCA或特征重要性筛选
- **数据采样**: 对大数据集进行分层采样
- **异常值处理**: 合理处理而非简单删除

#### 算法层面优化
- **参数调优**: 使用网格搜索找到最优参数
- **模型集成**: 结合多个模型的预测结果
- **交叉验证**: 使用合适的CV折叠数

#### 系统层面优化
```python
# 增加内存使用限制
import pandas as pd
pd.set_option('display.max_rows', 1000)

# 并行计算
from joblib import Parallel, delayed
results = Parallel(n_jobs=-1)(delayed(process)(item) for item in items)
```

### 📊 监控与日志

#### 系统监控
```bash
# 监控系统资源
htop
iostat

# 监控Python进程
ps aux | grep python
```

#### 应用日志
```bash
# 实时查看日志
tail -f streamlit.log

# 分析错误日志
grep -i "error\|exception" streamlit.log

# 性能分析
grep -i "time\|performance" streamlit.log
```

## 🤝 贡献指南

### 开发流程
1. **Fork 项目** - 从主仓库创建分支
2. **克隆项目** - `git clone <your-fork-url>`
3. **创建功能分支** - `git checkout -b feature/your-feature`
4. **开发测试** - 编写代码并添加测试
5. **提交更改** - `git commit -m "feat: add new feature"`
6. **推送分支** - `git push origin feature/your-feature`
7. **创建 PR** - 提供详细的变更说明

### 代码规范
- 遵循 PEP 8 编码规范
- 添加适当的注释和文档字符串
- 确保所有测试通过
- 更新相关文档

### 提交信息规范
```
feat: 新功能
fix: 修复bug
docs: 文档更新
style: 代码格式化
refactor: 代码重构
test: 测试相关
chore: 构建或辅助工具变动
```

## 📄 许可证

本项目采用 **MIT 许可证** - 详见 [LICENSE](LICENSE) 文件

### 许可证要点
- ✅ 商业使用
- ✅ 修改和分发
- ✅ 私人使用
- ❗ 需要包含许可证和版权声明
- ❗ 软件按"原样"提供，不提供任何担保

## 📞 支持与社区

### 🆘 获取帮助
- **Issue 报告**: [GitHub Issues](../../issues)
- **功能请求**: [GitHub Discussions](../../discussions)
- **邮件支持**: [发送邮件](mailto:support@example.com)

### 📚 相关资源
- [Streamlit 文档](https://docs.streamlit.io/)
- [Scikit-learn 文档](https://scikit-learn.org/stable/)
- [Pandas 文档](https://pandas.pydata.org/docs/)

### 🌟 社区贡献
- 欢迎提交 Bug 报告
- 欢迎贡献新功能
- 欢迎改进文档
- 欢迎分享使用案例

## 🎯 发展路线图

### 🚀 即将发布 (v2.0)
- [x] **多编码支持** - UTF-8、GBK、GB2312、Latin1
- [x] **智能模型推荐** - 基于数据特征自动推荐
- [x] **增强数据预览** - 完整的统计信息展示
- [x] **性能优化** - 小数据集自适应处理

### 🔮 规划中功能
- [ ] **时间序列预测** - ARIMA、Prophet等时间序列模型
- [ ] **深度学习集成** - TensorFlow、PyTorch支持
- [ ] **自动机器学习** - AutoML功能集成
- [ ] **模型部署API** - RESTful API接口
- [ ] **多用户系统** - 用户管理和权限控制
- [ ] **实时预测** - 流数据处理能力
- [ ] **模型解释性** - SHAP值、LIME等解释工具
- [ ] **数据增强** - 智能数据扩充和合成
- [ ] **云端部署** - Docker容器化和云平台支持

### 📊 性能目标
- **训练速度**: 提升50%训练效率
- **预测精度**: 提高模型泛化能力
- **用户体验**: 优化界面响应速度
- **系统稳定性**: 99.9%可用性保证

---

## 🏆 致谢

感谢所有为此项目做出贡献的开发者和用户！

### 特别感谢
- [Streamlit](https://streamlit.io/) - 提供优秀的Web框架
- [Scikit-learn](https://scikit-learn.org/) - 强大的机器学习库
- [Plotly](https://plotly.com/) - 美观的数据可视化

### 贡献者
<a href="https://github.com/your-repo/data_forecast/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=your-repo/data_forecast" />
</a>

---

**🎉 感谢使用数据预测系统！如有任何问题或建议，欢迎联系我们。**

<div align="center">

**⭐ 如果这个项目对您有帮助，请给我们一个Star！**

[![GitHub stars](https://img.shields.io/github/stars/your-repo/data_forecast.svg?style=social&label=Star)](../../stargazers)
[![GitHub forks](https://img.shields.io/github/forks/your-repo/data_forecast.svg?style=social&label=Fork)](../../network/members)
[![GitHub issues](https://img.shields.io/github/issues/your-repo/data_forecast.svg)](../../issues)
[![License](https://img.shields.io/github/license/your-repo/data_forecast.svg)](LICENSE)

</div>