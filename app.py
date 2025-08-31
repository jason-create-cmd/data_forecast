import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from utils.data_processor import DataProcessor
from utils.model_trainer import ModelTrainer
from utils.predictor import Predictor
import os
import joblib

# 设置页面配置
st.set_page_config(
    page_title="数据预测系统",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

def main():
    st.title("📊 数据预测系统")
    st.markdown("---")
    
    # 初始化session state
    if 'data' not in st.session_state:
        st.session_state.data = None
    if 'model' not in st.session_state:
        st.session_state.model = None
    if 'processor' not in st.session_state:
        st.session_state.processor = None
    if 'trainer' not in st.session_state:
        st.session_state.trainer = None
    if 'predictor' not in st.session_state:
        st.session_state.predictor = None
    
    # 侧边栏
    st.sidebar.title("🔧 功能菜单")
    
    # 文件上传
    st.sidebar.header("📁 数据上传")
    uploaded_file = st.sidebar.file_uploader(
        "上传Excel或CSV文件",
        type=['xlsx', 'xls', 'csv'],
        help="支持Excel和CSV格式文件"
    )
    
    # 智能推荐
    if uploaded_file is not None and st.session_state.data is not None:
        st.sidebar.header("🤖 智能推荐")
        
        # 检测数据特征
        data_size = len(st.session_state.data)
        last_col = st.session_state.data.columns[-1]
        
        st.sidebar.write(f"**数据量**: {data_size} 行")
        st.sidebar.write(f"**目标变量**: {last_col}")
        
        # 基于数据量推荐模型
        if data_size <= 10:
            recommended_model = "SVR"
            reason = "小数据集推荐"
        elif data_size <= 30:
            recommended_model = "随机森林"
            reason = "中等数据集推荐"
        else:
            recommended_model = "梯度提升"
            reason = "大数据集推荐"
        
        st.sidebar.success(f"**推荐模型**: {recommended_model}")
        st.sidebar.info(f"**原因**: {reason}")
        
        # 性价比预测特殊推荐
        if last_col in ['约成本', '性价比']:
            st.sidebar.warning("💡 性价比预测场景")
            st.sidebar.write("推荐使用梯度提升模型")
            st.sidebar.write("重点关注字母数量和处理时长")
    
    if uploaded_file is not None:
        try:
            # 读取文件
            if uploaded_file.name.endswith('.csv'):
                # 尝试多种编码
                encodings = ['utf-8', 'gbk', 'gb2312', 'latin1']
                df = None
                for encoding in encodings:
                    try:
                        df = pd.read_csv(uploaded_file, encoding=encoding)
                        break
                    except:
                        continue
                
                if df is None:
                    raise ValueError("无法读取CSV文件，请检查文件编码")
            else:
                df = pd.read_excel(uploaded_file)
            
            # 数据验证
            if df.empty:
                raise ValueError("数据文件为空")
            
            if len(df.columns) < 2:
                raise ValueError("数据至少需要包含2列")
            
            if len(df) < 2:
                raise ValueError("数据至少需要包含2行")
            
            # 清理列名中的空白字符
            df.columns = df.columns.str.strip()
            
            st.session_state.data = df
            st.session_state.processor = DataProcessor(df)
            
            # 显示数据加载成功信息
            st.success(f"🎉 文件上传成功！")
            st.write(f"📊 数据形状: {df.shape[0]} 行 × {df.shape[1]} 列")
            st.write(f"📋 列名: {', '.join(df.columns.tolist())}")
            st.write(f"🎯 目标变量: {df.columns[-1]}")
            
        except Exception as e:
            st.error(f"❌ 文件读取失败: {str(e)}")
            st.error("💡 请确保文件格式正确，建议使用UTF-8编码的CSV文件")
            
            # 显示文件信息以便调试
            try:
                st.write(f"📁 文件名: {uploaded_file.name}")
                st.write(f"📏 文件大小: {uploaded_file.size} 字节")
                st.write(f"📝 文件类型: {uploaded_file.type}")
            except:
                pass
    
    # 主要内容区域
    if st.session_state.data is not None:
        # 创建标签页
        tab1, tab2, tab3, tab4 = st.tabs(["📋 数据预览", "🔍 数据分析", "🤖 模型训练", "📈 预测结果"])
        
        with tab1:
            show_data_preview()
        
        with tab2:
            show_data_analysis()
        
        with tab3:
            show_model_training()
        
        with tab4:
            show_prediction_results()
    
    else:
        # 显示欢迎页面
        show_welcome_page()

def show_welcome_page():
    st.markdown("""
    ## 🎯 欢迎使用数据预测系统！
    
    本系统是一个功能强大的机器学习平台，可以帮助您：
    
    1. **📁 数据上传** - 支持Excel和CSV格式文件
    2. **🔧 数据预处理** - 自动处理缺失值、异常值和特征工程
    3. **📊 特征分析** - 探索数据特征、相关性和分布
    4. **🤖 模型训练** - 使用多种机器学习算法进行训练
    5. **📈 预测分析** - 预测目标变量并分析特征重要性
    
    ---
    
    ## 🚀 快速开始指南
    
    ### 使用步骤：
    1. **上传数据** → 在左侧边栏选择Excel或CSV文件
    2. **自动处理** → 系统自动预处理数据（最后一列为预测目标）
    3. **选择模型** → 根据数据特点选择合适的机器学习模型
    4. **训练分析** → 查看训练结果和特征重要性
    5. **预测应用** → 使用训练好的模型进行新数据预测
    
    ---
    
    ## 📋 数据格式要求
    
    | 要求 | 说明 |
    |------|------|
| **文件格式** | Excel (.xlsx, .xls) 或 CSV (.csv) |
| **数据要求** | 至少包含2列，最后一列为预测目标变量 |
| **数据量** | 建议≥10行，小数据集也能处理 |
| **编码格式** | 建议使用UTF-8编码 |
| **特征类型** | 支持数值型和分类型特征 |
    
    ---
    
    ## 🤖 模型选择指南
    
    ### 💡 基于您的demo数据（性价比预测）分析：
    - **关键影响因素**：字母数量 (r=0.94)、处理时长 (r=0.54)
    - **推荐模型**：梯度提升 (R²=0.53) 或 随机森林 (R²=0.42)
    - **最佳配置**：测试集比例25-30%，开启网格搜索优化
    
    ### 📊 模型应用场景：
    
    | 模型 | 适用场景 | 优点 | 缺点 | 推荐数据量 |
    |------|----------|------|------|-----------|
    | **📈 线性回归** | 线性关系、简单预测 | 解释性强、计算快速 | 对非线性关系效果差 | ≥50样本 |
    | **🌳 随机森林** | 复杂关系、特征重要性 | 抗过拟合、处理非线性 | 计算较慢、黑盒模型 | ≥20样本 |
    | **🚀 梯度提升** | 高精度预测、结构化数据 | 精度高、特征重要性 | 参数调优复杂 | ≥30样本 |
    | **🎯 SVR** | 小数据集、非线性关系 | 适合小样本、高维特征 | 对参数敏感、速度慢 | ≥10样本 |
    
    ---
    
    ## 🎯 模型选择建议
    
    ### 📊 基于数据量选择：
    - **≤10样本** → SVR 或 线性回归
    - **11-30样本** → 随机森林 或 梯度提升
    - **31-100样本** → 任意模型，推荐梯度提升
    - **>100样本** → 任意模型，根据精度需求选择
    
    ### 🔍 基于数据特征选择：
    - **线性关系明显** → 线性回归
    - **非线性关系复杂** → 随机森林、梯度提升
    - **特征维度高** → SVR、随机森林
    - **需要特征重要性** → 随机森林、梯度提升
    
    ---
    
    ## ⚡ 性能优化建议
    
    ### 🎯 小数据集（<50样本）：
    - 增加测试集比例至25-40%
    - 关闭网格搜索或简化参数搜索
    - 优先使用SVR或随机森林
    
    ### 📊 大数据集（>100样本）：
    - 使用标准20%测试集比例
    - 开启网格搜索优化参数
    - 推荐梯度提升或随机森林
    
    ---
    
    ## 💡 使用技巧
    
    1. **🔍 数据探索** → 先查看相关性分析，了解特征关系
    2. **📈 模型对比** → 尝试多个模型，选择最佳性能
    3. **⚙️ 参数调优** → 小数据集简化参数，大数据集使用网格搜索
    4. **📊 结果分析** → 关注特征重要性，优化输入特征
    5. **🔮 预测应用** → 使用训练好的模型进行实际预测
    
    ---
    
    ### 🆘 遇到问题？
    - 检查数据格式是否正确
    - 确保最后一列为预测目标
    - 尝试不同的测试集比例
    - 查看错误提示和建议
    
    **现在开始上传您的数据文件吧！** 🚀
    """)

def show_data_preview():
    st.header("📋 数据预览")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("原始数据")
        st.dataframe(st.session_state.data.head(10))
        st.write(f"数据形状: {st.session_state.data.shape}")
        
    with col2:
        st.subheader("数据信息")
        # 创建数据信息表格
        info_data = {
            '列名': st.session_state.data.columns.tolist(),
            '数据类型': [str(dtype) for dtype in st.session_state.data.dtypes],
            '非空值数量': st.session_state.data.count().tolist(),
            '缺失值数量': st.session_state.data.isnull().sum().tolist()
        }
        info_df = pd.DataFrame(info_data)
        st.dataframe(info_df)
    
    # 数据统计
    st.subheader("📊 数据统计")
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("数值型统计:")
        numeric_cols = st.session_state.data.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            st.dataframe(st.session_state.data[numeric_cols].describe())
        else:
            st.info("没有数值型列")
    
    with col2:
        st.write("缺失值统计:")
        missing_data = st.session_state.data.isnull().sum()
        missing_df = pd.DataFrame({
            '列名': missing_data.index,
            '缺失值数量': missing_data.values,
            '缺失比例': (missing_data.values / len(st.session_state.data)) * 100
        })
        # 只显示有缺失值的列
        missing_df = missing_df[missing_df['缺失值数量'] > 0]
        if len(missing_df) > 0:
            st.dataframe(missing_df)
        else:
            st.success("✅ 数据完整，无缺失值")
    
    # 数据分布预览
    st.subheader("📈 数据分布预览")
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("前5行数据:")
        st.dataframe(st.session_state.data.head())
    
    with col2:
        st.write("后5行数据:")
        st.dataframe(st.session_state.data.tail())
    
    # 目标变量信息
    target_col = st.session_state.data.columns[-1]
    st.subheader(f"🎯 目标变量分析 ({target_col})")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("最小值", f"{st.session_state.data[target_col].min():.4f}")
    
    with col2:
        st.metric("最大值", f"{st.session_state.data[target_col].max():.4f}")
    
    with col3:
        st.metric("平均值", f"{st.session_state.data[target_col].mean():.4f}")
    
    # 显示目标变量分布
    if st.session_state.data[target_col].dtype in ['int64', 'float64']:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.hist(st.session_state.data[target_col], bins=20, alpha=0.7, edgecolor='black')
        ax.set_title(f'{target_col} 分布')
        ax.set_xlabel(target_col)
        ax.set_ylabel('频次')
        st.pyplot(fig)

def show_data_analysis():
    st.header("🔍 数据分析")
    
    if st.session_state.processor is None:
        st.warning("请先上传数据文件")
        return
    
    try:
        # 数据预处理
        processed_data = st.session_state.processor.preprocess_data()
        
        # 相关性分析
        st.subheader("📈 相关性分析")
        corr_matrix = processed_data.corr()
        
        # 根据特征数量动态调整图表大小和参数
        n_features = len(corr_matrix.columns)
        if n_features <= 10:
            fig_size = (10, 8)
            font_size = 10
            annot_font_size = 9
        elif n_features <= 20:
            fig_size = (12, 10)
            font_size = 8
            annot_font_size = 7
        else:
            fig_size = (16, 14)
            font_size = 6
            annot_font_size = 5
        
        fig, ax = plt.subplots(figsize=fig_size)
        
        # 优化热力图显示
        sns.heatmap(
            corr_matrix, 
            annot=True, 
            cmap='coolwarm', 
            center=0,
            ax=ax,
            fmt='.2f',  # 格式化显示两位小数
            annot_kws={'size': annot_font_size},
            cbar_kws={'shrink': 0.8},
            square=True,  # 保持方形
            linewidths=0.5  # 添加网格线
        )
        
        # 优化标题和标签
        ax.set_title('特征相关性热力图', fontsize=font_size+2, pad=20)
        
        # 旋转x轴标签以避免重叠
        plt.xticks(rotation=45, ha='right', fontsize=font_size)
        plt.yticks(rotation=0, fontsize=font_size)
        
        # 调整布局
        plt.tight_layout()
        
        st.pyplot(fig)
        
        # 添加相关性数值排序表格
        st.subheader("🔝 高相关性特征对")
        
        # 找出高相关性特征对（绝对值大于0.7）
        high_corr_pairs = []
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                corr_value = corr_matrix.iloc[i, j]
                if abs(corr_value) > 0.7:
                    high_corr_pairs.append({
                        '特征1': corr_matrix.columns[i],
                        '特征2': corr_matrix.columns[j],
                        '相关系数': corr_value
                    })
        
        if high_corr_pairs:
            # 按相关系数绝对值排序
            high_corr_df = pd.DataFrame(high_corr_pairs)
            high_corr_df = high_corr_df.reindex(high_corr_df['相关系数'].abs().sort_values(ascending=False).index)
            
            st.dataframe(high_corr_df.style.background_gradient(cmap='coolwarm', subset=['相关系数']))
        else:
            st.info("未发现高度相关的特征对（|r| > 0.7）")
        
        # 添加交互式相关性矩阵查看器
        st.subheader("🔍 交互式相关性矩阵")
        
        # 创建可筛选的相关性表格
        corr_df = corr_matrix.copy()
        
        # 添加筛选选项
        col1, col2 = st.columns(2)
        
        with col1:
            # 选择要查看的特征
            selected_features = st.multiselect(
                "选择要查看的特征",
                corr_matrix.columns.tolist(),
                default=corr_matrix.columns[:8].tolist() if len(corr_matrix.columns) > 8 else corr_matrix.columns.tolist()
            )
        
        with col2:
            # 设置相关性阈值
            corr_threshold = st.slider(
                "相关性阈值显示",
                min_value=0.0,
                max_value=1.0,
                value=0.0,
                step=0.1
            )
        
        if selected_features:
            # 筛选特征和相关性值
            filtered_corr = corr_df[selected_features].loc[selected_features]
            
            # 应用阈值筛选
            if corr_threshold > 0:
                # 创建掩码
                mask = (filtered_corr.abs() >= corr_threshold) | (np.eye(len(filtered_corr), dtype=bool))
                filtered_corr_masked = filtered_corr.where(mask)
                
                # 显示筛选后的相关性矩阵
                st.write(f"显示 |r| ≥ {corr_threshold} 的相关性:")
                st.dataframe(
                    filtered_corr_masked.style.background_gradient(cmap='coolwarm', axis=None)
                    .format("{:.2f}")
                    .set_properties(**{'text-align': 'center'})
                )
            else:
                # 显示完整的相关性矩阵
                st.write("完整相关性矩阵:")
                st.dataframe(
                    filtered_corr.style.background_gradient(cmap='coolwarm', axis=None)
                    .format("{:.2f}")
                    .set_properties(**{'text-align': 'center'})
                )
        
        # 添加相关性分析建议
        st.subheader("💡 相关性分析建议")
        
        # 计算多重共线性统计
        high_corr_count = len(high_corr_pairs)
        total_possible_pairs = len(corr_matrix.columns) * (len(corr_matrix.columns) - 1) // 2
        
        if high_corr_count > 0:
            st.warning(f"发现 {high_corr_count} 对高度相关的特征，占总可能组合的 {high_corr_count/total_possible_pairs*100:.1f}%")
            st.write("建议：")
            st.write("- 考虑移除高度相关的特征以避免多重共线性")
            st.write("- 或者使用主成分分析(PCA)进行特征降维")
        else:
            st.success("特征间相关性较低，适合直接用于建模")
        
        # 目标变量相关性分析
        if len(processed_data.columns) > 1:
            target_col = processed_data.columns[-1]  # 假设最后一列是目标变量
            target_corr = corr_matrix[target_col].drop(target_col).abs().sort_values(ascending=False)
            
            st.write(f"**与目标变量({target_col})的相关性排序:**")
            top_features = target_corr.head(5)
            for feature, corr in top_features.items():
                st.write(f"- {feature}: {corr:.3f}")
        
    except Exception as e:
        st.error(f"数据分析失败: {str(e)}")
        return
    
    # 特征分布
    st.subheader("📊 特征分布")
    numeric_columns = processed_data.select_dtypes(include=[np.number]).columns
    
    if len(numeric_columns) > 0:
        # 选择要显示的特征
        selected_features = st.multiselect(
            "选择要显示的特征",
            numeric_columns,
            default=numeric_columns[:4]
        )
        
        if selected_features:
            fig, axes = plt.subplots(2, 2, figsize=(12, 8))
            axes = axes.ravel()
            
            for i, feature in enumerate(selected_features[:4]):
                if i < len(axes):
                    axes[i].hist(processed_data[feature], bins=30, alpha=0.7)
                    axes[i].set_title(f'{feature} 分布')
                    axes[i].set_xlabel(feature)
                    axes[i].set_ylabel('频次')
            
            plt.tight_layout()
            st.pyplot(fig)

def show_model_training():
    st.header("🤖 模型训练")
    
    if st.session_state.data is None:
        st.warning("请先上传数据文件")
        return
    
    try:
        # 初始化模型训练器
        if st.session_state.trainer is None:
            st.session_state.trainer = ModelTrainer(st.session_state.data)
        
        # 模型选择
        st.subheader("🔧 模型配置")
        
        # 检测是否为性价比预测场景
        is_cost_prediction = False
        if st.session_state.data is not None:
            if '约成本' in st.session_state.data.columns:
                is_cost_prediction = True
            elif '性价比' in st.session_state.data.columns:
                is_cost_prediction = True
        
        # 添加模型推荐
        if is_cost_prediction:
            st.info("💡 **性价比预测场景检测到！**")
            st.write("基于demo数据分析推荐：")
            st.write("- **最佳模型**: 梯度提升 (R²=0.53)")
            st.write("- **次优模型**: 随机森林 (R²=0.42)")
            st.write("- **关键特征**: 字母数量 (r=0.94)、处理时长 (r=0.54)")
        
        col1, col2 = st.columns(2)
        
        with col1:
            model_type = st.selectbox(
                "选择模型类型",
                ['linear_regression', 'random_forest', 'gradient_boosting', 'svr'],
                format_func=lambda x: {
                    'linear_regression': '线性回归',
                    'random_forest': '随机森林',
                    'gradient_boosting': '梯度提升',
                    'svr': '支持向量回归'
                }[x]
            )
            
            # 显示模型说明
            model_descriptions = {
                'linear_regression': '适合线性关系，解释性强',
                'random_forest': '适合复杂关系，抗过拟合',
                'gradient_boosting': '高精度，适合结构化数据',
                'svr': '适合小数据集，非线性关系'
            }
            st.info(f"💡 {model_descriptions[model_type]}")
        
        with col2:
            # 根据数据集大小动态调整测试集比例范围
            data_size = len(st.session_state.data)
            if data_size <= 20:
                min_test = 0.15
                max_test = 0.4
                default_test = 0.25
                step = 0.05
                help_text = "小数据集建议测试集比例25%-40%"
            elif data_size <= 50:
                min_test = 0.1
                max_test = 0.35
                default_test = 0.2
                step = 0.05
                help_text = "中等数据集建议测试集比例20%-35%"
            else:
                min_test = 0.1
                max_test = 0.3
                default_test = 0.2
                step = 0.05
                help_text = "大数据集建议测试集比例10%-30%"
            
            test_size = st.slider("测试集比例", min_test, max_test, default_test, step, help=help_text)
        
        # 高级选项
        with st.expander("高级选项"):
            use_grid_search = st.checkbox("使用网格搜索优化参数", value=True)
            if use_grid_search:
                st.info("网格搜索会自动寻找最佳参数，但需要更多时间")
        
        # 训练按钮
        if st.button("🚀 开始训练", type="primary"):
            with st.spinner("模型训练中..."):
                try:
                    # 训练模型
                    model_results = st.session_state.trainer.train_model(
                        model_type=model_type,
                        test_size=test_size,
                        use_grid_search=use_grid_search
                    )
                    
                    st.session_state.model = model_results
                    st.success("模型训练完成！")
                    
                    # 显示训练结果
                    show_training_results(model_results)
                    
                    # 特殊提示：线性回归模型
                    if model_type == 'linear_regression':
                        st.info("💡 线性回归模型提示：如果特征间存在高度相关性，建议考虑使用正则化或特征选择来提高模型稳定性。")
                    
                except ValueError as e:
                    st.error(f"模型训练失败: {str(e)}")
                    if "normalize" in str(e):
                        st.error("检测到参数配置问题，已自动修复，请重试。")
                    else:
                        st.error("请检查数据格式和内容是否正确")
                except Exception as e:
                    st.error(f"模型训练失败: {str(e)}")
                    st.error("请检查数据格式和内容是否正确")
    
    except Exception as e:
        st.error(f"模型训练器初始化失败: {str(e)}")

def show_training_results(results):
    st.subheader("📊 训练结果")
    
    # 模型性能指标
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("R² 分数", f"{results['r2_score']:.4f}")
    
    with col2:
        st.metric("均方误差 (MSE)", f"{results['mse']:.4f}")
    
    with col3:
        st.metric("平均绝对误差 (MAE)", f"{results['mae']:.4f}")
    
    # 预测 vs 实际值对比图
    st.subheader("📈 预测值 vs 实际值")
    
    fig = px.scatter(
        x=results['y_test'],
        y=results['y_pred'],
        labels={'x': '实际值', 'y': '预测值'},
        title='预测值与实际值对比'
    )
    
    # 添加对角线
    fig.add_trace(
        go.Scatter(
            x=[results['y_test'].min(), results['y_test'].max()],
            y=[results['y_test'].min(), results['y_test'].max()],
            mode='lines',
            line=dict(color='red', dash='dash'),
            name='完美预测线'
        )
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # 残差图
    st.subheader("📊 残差分析")
    
    residuals = results['y_test'] - results['y_pred']
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # 残差散点图
    axes[0].scatter(results['y_pred'], residuals, alpha=0.6)
    axes[0].axhline(y=0, color='r', linestyle='--')
    axes[0].set_xlabel('预测值')
    axes[0].set_ylabel('残差')
    axes[0].set_title('残差散点图')
    
    # 残差直方图
    axes[1].hist(residuals, bins=30, alpha=0.7, edgecolor='black')
    axes[1].set_xlabel('残差')
    axes[1].set_ylabel('频次')
    axes[1].set_title('残差分布')
    
    plt.tight_layout()
    st.pyplot(fig)

def show_prediction_results():
    st.header("📈 预测结果")
    
    if st.session_state.model is None:
        st.warning("请先训练模型")
        return
    
    # 初始化预测器
    if st.session_state.predictor is None:
        st.session_state.predictor = Predictor(st.session_state.trainer)
    
    # 特征重要性分析
    st.subheader("🔍 特征重要性分析")
    
    if hasattr(st.session_state.trainer.model, 'feature_importances_'):
        feature_importance = st.session_state.trainer.get_feature_importance()
        
        fig = px.bar(
            x=feature_importance.values,
            y=feature_importance.index,
            orientation='h',
            title='特征重要性排序'
        )
        fig.update_layout(yaxis={'categoryorder': 'total ascending'})
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("当前模型不支持特征重要性分析")
    
    # 新数据预测
    st.subheader("🔮 新数据预测")
    
    # 生成示例数据或允许用户输入
    if st.button("生成示例预测"):
        example_data = st.session_state.predictor.generate_example_data()
        st.write("示例数据:")
        st.dataframe(example_data)
        
        # 进行预测
        predictions = st.session_state.predictor.predict(example_data)
        
        st.write("预测结果:")
        st.dataframe(predictions)
    
    # 手动输入预测
    st.subheader("📝 手动输入预测")
    
    if st.button("手动输入数据"):
        show_manual_input()

def show_manual_input():
    """显示手动输入数据的界面"""
    if st.session_state.trainer is None:
        st.warning("请先训练模型")
        return
    
    # 获取特征名称
    feature_names = st.session_state.trainer.feature_names
    
    st.write("请输入每个特征的值:")
    
    input_data = {}
    for feature in feature_names:
        input_data[feature] = st.number_input(f"{feature}", value=0.0)
    
    if st.button("🔮 进行预测"):
        # 创建输入DataFrame
        input_df = pd.DataFrame([input_data])
        
        # 进行预测
        try:
            prediction = st.session_state.predictor.predict(input_df)
            st.success(f"预测结果: {prediction.iloc[0, 0]:.4f}")
        except Exception as e:
            st.error(f"预测失败: {str(e)}")

if __name__ == "__main__":
    main()