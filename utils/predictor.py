import pandas as pd
import numpy as np
from utils.model_trainer import ModelTrainer
from utils.data_processor import DataProcessor
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

class Predictor:
    """预测器类"""
    
    def __init__(self, trainer):
        """
        初始化预测器
        
        Args:
            trainer: ModelTrainer 训练好的模型训练器
        """
        self.trainer = trainer
        self.model = trainer.model
        self.feature_names = trainer.feature_names
        self.target_name = trainer.target_name
        self.processor = trainer.processor
        
    def predict(self, data):
        """
        对新数据进行预测
        
        Args:
            data: pandas DataFrame 输入数据
            
        Returns:
            pandas.DataFrame: 预测结果
        """
        if self.model is None:
            raise ValueError("模型未训练，请先训练模型")
        
        # 数据预处理
        processed_data = self._preprocess_input_data(data)
        
        # 进行预测
        predictions = self.model.predict(processed_data)
        
        # 创建结果DataFrame
        results = pd.DataFrame({
            '预测值': predictions
        }, index=data.index)
        
        # 添加预测区间
        if hasattr(self.model, 'predict'):
            try:
                # 尝试获取预测区间
                confidence_intervals = self._get_prediction_intervals(processed_data)
                if confidence_intervals is not None:
                    results['预测下限'] = confidence_intervals[:, 0]
                    results['预测上限'] = confidence_intervals[:, 1]
            except:
                pass
        
        return results
    
    def _preprocess_input_data(self, data):
        """
        预处理输入数据
        
        Args:
            data: pandas DataFrame 原始数据
            
        Returns:
            pandas.DataFrame: 预处理后的数据
        """
        processed_data = data.copy()
        
        # 应用与训练数据相同的预处理
        # 1. 处理缺失值
        processed_data = self._handle_missing_values(processed_data)
        
        # 2. 编码分类变量
        processed_data = self._encode_categorical(processed_data)
        
        # 3. 特征工程
        processed_data = self._apply_feature_engineering(processed_data)
        
        # 4. 标准化
        processed_data = self._apply_scaling(processed_data)
        
        # 确保特征顺序一致
        processed_data = processed_data[self.feature_names]
        
        return processed_data
    
    def _handle_missing_values(self, data):
        """处理缺失值"""
        for column in data.columns:
            if data[column].isnull().sum() > 0:
                if pd.api.types.is_numeric_dtype(data[column]):
                    data[column] = data[column].fillna(data[column].median())
                else:
                    data[column] = data[column].fillna(data[column].mode()[0])
        return data
    
    def _encode_categorical(self, data):
        """编码分类变量"""
        categorical_columns = data.select_dtypes(include=['object']).columns
        
        for column in categorical_columns:
            if column in self.processor.label_encoders:
                # 使用训练时的编码器
                encoder = self.processor.label_encoders[column]
                
                # 处理未见过的类别
                unique_values = data[column].unique()
                known_classes = set(encoder.classes_)
                
                for value in unique_values:
                    if value not in known_classes:
                        # 将未知类别映射到最常见的类别
                        data[column] = data[column].replace(value, encoder.classes_[0])
                
                data[column] = encoder.transform(data[column].astype(str))
            else:
                # 如果没有预训练的编码器，使用简单的标签编码
                from sklearn.preprocessing import LabelEncoder
                encoder = LabelEncoder()
                data[column] = encoder.fit_transform(data[column].astype(str))
        
        return data
    
    def _apply_feature_engineering(self, data):
        """应用特征工程"""
        engineered_data = data.copy()
        
        # 创建交互特征
        numeric_columns = data.select_dtypes(include=[np.number]).columns
        if len(numeric_columns) > 1:
            # 添加数值特征的乘积特征
            for i in range(min(3, len(numeric_columns)-1)):
                for j in range(i+1, min(i+4, len(numeric_columns))):
                    col1 = numeric_columns[i]
                    col2 = numeric_columns[j]
                    if f'{col1}_{col2}_interaction' in self.feature_names:
                        engineered_data[f'{col1}_{col2}_interaction'] = data[col1] * data[col2]
        
        # 添加多项式特征
        if len(numeric_columns) > 0:
            for col in numeric_columns[:3]:
                if f'{col}_squared' in self.feature_names:
                    engineered_data[f'{col}_squared'] = data[col] ** 2
                if f'{col}_cubed' in self.feature_names:
                    engineered_data[f'{col}_cubed'] = data[col] ** 3
        
        return engineered_data
    
    def _apply_scaling(self, data):
        """应用标准化"""
        if self.processor.scaler is not None:
            numeric_columns = data.select_dtypes(include=[np.number]).columns
            if len(numeric_columns) > 0:
                scaled_data = self.processor.scaler.transform(data[numeric_columns])
                scaled_df = pd.DataFrame(scaled_data, columns=numeric_columns, index=data.index)
                
                # 保持非数值列不变
                non_numeric_columns = data.select_dtypes(exclude=[np.number]).columns
                if len(non_numeric_columns) > 0:
                    scaled_df = pd.concat([scaled_df, data[non_numeric_columns]], axis=1)
                
                return scaled_df
        
        return data
    
    def _get_prediction_intervals(self, data, confidence=0.95):
        """
        获取预测区间
        
        Args:
            data: pandas DataFrame 输入数据
            confidence: float 置信度
            
        Returns:
            numpy.ndarray: 预测区间 [下限, 上限]
        """
        try:
            # 对于支持预测区间的模型
            if hasattr(self.model, 'predict'):
                # 这里使用简单的标准误差方法
                predictions = self.model.predict(data)
                
                # 计算残差的标准差
                if hasattr(self.trainer, 'y_test') and hasattr(self.trainer, 'y_pred'):
                    residuals = self.trainer.y_test - self.trainer.y_pred
                    std_error = np.std(residuals)
                    
                    # 计算置信区间
                    z_score = 1.96  # 95% 置信度
                    margin_of_error = z_score * std_error
                    
                    intervals = np.column_stack([
                        predictions - margin_of_error,
                        predictions + margin_of_error
                    ])
                    
                    return intervals
        except:
            pass
        
        return None
    
    def generate_example_data(self, num_samples=5):
        """
        生成示例数据用于预测
        
        Args:
            num_samples: int 生成样本数量
            
        Returns:
            pandas.DataFrame: 示例数据
        """
        # 获取训练数据的统计信息
        if hasattr(self.trainer, 'X_train'):
            train_data = self.trainer.X_train
            
            # 反向转换获取原始尺度的数据
            if hasattr(self.processor, 'scaler') and self.processor.scaler is not None:
                try:
                    original_data = self.processor.inverse_transform(train_data)
                except:
                    original_data = train_data
            else:
                original_data = train_data
            
            # 生成基于训练数据分布的示例数据
            example_data = []
            
            for _ in range(num_samples):
                sample = {}
                for feature in self.feature_names:
                    if feature in original_data.columns:
                        # 从训练数据中随机采样
                        sample[feature] = np.random.choice(original_data[feature])
                    else:
                        # 如果特征不在原始数据中，使用默认值
                        sample[feature] = 0.0
                
                example_data.append(sample)
            
            return pd.DataFrame(example_data)
        
        else:
            # 如果没有训练数据，生成简单的示例数据
            example_data = {}
            for feature in self.feature_names:
                example_data[feature] = np.random.normal(0, 1, num_samples)
            
            return pd.DataFrame(example_data)
    
    def analyze_feature_importance(self):
        """
        分析特征重要性
        
        Returns:
            dict: 特征重要性分析结果
        """
        if self.model is None:
            raise ValueError("模型未训练")
        
        # 获取特征重要性
        importance = self.trainer.get_feature_importance()
        
        # 创建分析结果
        analysis = {
            'feature_importance': importance,
            'top_features': importance.head(10).index.tolist(),
            'importance_summary': {
                'most_important': importance.idxmax(),
                'least_important': importance.idxmin(),
                'importance_range': importance.max() - importance.min(),
                'avg_importance': importance.mean()
            }
        }
        
        return analysis
    
    def create_prediction_dashboard(self, data, predictions):
        """
        创建预测分析仪表板
        
        Args:
            data: pandas DataFrame 输入数据
            predictions: pandas.DataFrame 预测结果
            
        Returns:
            plotly.graph_objects.Figure: 仪表板图表
        """
        # 创建子图
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('预测值分布', '特征重要性', '预测结果对比', '残差分析'),
            specs=[[{"type": "histogram"}, {"type": "bar"}],
                   [{"type": "scatter"}, {"type": "histogram"}]]
        )
        
        # 1. 预测值分布
        fig.add_trace(
            go.Histogram(x=predictions['预测值'], name='预测值分布', nbinsx=20),
            row=1, col=1
        )
        
        # 2. 特征重要性
        if hasattr(self.trainer, 'get_feature_importance'):
            importance = self.trainer.get_feature_importance().head(10)
            fig.add_trace(
                go.Bar(x=importance.values, y=importance.index, orientation='h', name='特征重要性'),
                row=1, col=2
            )
        
        # 3. 预测结果对比（如果有实际值）
        if self.target_name in data.columns:
            actual_values = data[self.target_name]
            fig.add_trace(
                go.Scatter(x=actual_values, y=predictions['预测值'], mode='markers', name='实际 vs 预测'),
                row=2, col=1
            )
            
            # 添加对角线
            min_val = min(actual_values.min(), predictions['预测值'].min())
            max_val = max(actual_values.max(), predictions['预测值'].max())
            fig.add_trace(
                go.Scatter(x=[min_val, max_val], y=[min_val, max_val], mode='lines', name='完美预测线'),
                row=2, col=1
            )
        
        # 4. 残差分析
        if self.target_name in data.columns:
            residuals = actual_values - predictions['预测值']
            fig.add_trace(
                go.Histogram(x=residuals, name='残差分布', nbinsx=20),
                row=2, col=2
            )
        
        # 更新布局
        fig.update_layout(
            height=800,
            showlegend=True,
            title_text="预测分析仪表板"
        )
        
        return fig
    
    def batch_predict(self, data_list):
        """
        批量预测
        
        Args:
            data_list: list 数据列表
            
        Returns:
            list: 预测结果列表
        """
        results = []
        
        for i, data in enumerate(data_list):
            try:
                prediction = self.predict(data)
                results.append({
                    'sample_id': i,
                    'prediction': prediction.iloc[0, 0] if len(prediction) > 0 else None,
                    'success': True,
                    'error': None
                })
            except Exception as e:
                results.append({
                    'sample_id': i,
                    'prediction': None,
                    'success': False,
                    'error': str(e)
                })
        
        return results
    
    def export_predictions(self, data, output_path):
        """
        导出预测结果
        
        Args:
            data: pandas DataFrame 输入数据
            output_path: str 输出路径
        """
        # 进行预测
        predictions = self.predict(data)
        
        # 合并原始数据和预测结果
        result_data = pd.concat([data, predictions], axis=1)
        
        # 保存到文件
        if output_path.endswith('.csv'):
            result_data.to_csv(output_path, index=False, encoding='utf-8')
        elif output_path.endswith('.xlsx'):
            result_data.to_excel(output_path, index=False)
        else:
            raise ValueError("不支持的文件格式，请使用 .csv 或 .xlsx")
        
        print(f"预测结果已导出到: {output_path}")
    
    def get_model_insights(self):
        """
        获取模型洞察
        
        Returns:
            dict: 模型洞察信息
        """
        if self.model is None:
            raise ValueError("模型未训练")
        
        insights = {
            'model_type': self.trainer.model_type,
            'performance_metrics': {
                'r2_score': self.trainer.model_results['r2_score'],
                'mse': self.trainer.model_results['mse'],
                'mae': self.trainer.model_results['mae']
            },
            'data_characteristics': {
                'feature_count': len(self.feature_names),
                'training_samples': len(self.trainer.X_train),
                'test_samples': len(self.trainer.X_test)
            },
            'recommendations': self._generate_recommendations()
        }
        
        return insights
    
    def _generate_recommendations(self):
        """生成模型改进建议"""
        recommendations = []
        
        # 基于R²分数的建议
        r2_score = self.trainer.model_results['r2_score']
        if r2_score < 0.7:
            recommendations.append("模型性能一般，建议尝试其他算法或增加特征工程")
        elif r2_score < 0.9:
            recommendations.append("模型性能良好，可以考虑进一步优化超参数")
        else:
            recommendations.append("模型性能优秀，可以考虑部署使用")
        
        # 基于特征数量的建议
        if len(self.feature_names) < 5:
            recommendations.append("特征数量较少，建议收集更多特征数据")
        elif len(self.feature_names) > 50:
            recommendations.append("特征数量较多，建议进行特征选择")
        
        # 基于数据量的建议
        if len(self.trainer.X_train) < 100:
            recommendations.append("训练数据较少，建议增加训练样本")
        
        return recommendations