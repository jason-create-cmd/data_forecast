import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder, MinMaxScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_regression, mutual_info_regression
import warnings
warnings.filterwarnings('ignore')

class DataProcessor:
    """数据预处理类"""
    
    def __init__(self, data):
        """
        初始化数据处理器
        
        Args:
            data: pandas DataFrame 原始数据
        """
        self.data = data.copy()
        self.processed_data = None
        self.scaler = None
        self.imputer = None
        self.label_encoders = {}
        self.feature_names = None
        self.target_name = None
        
    def preprocess_data(self, target_column=None):
        """
        数据预处理主函数
        
        Args:
            target_column: str 目标列名，如果为None则使用最后一列
            
        Returns:
            pandas.DataFrame 处理后的数据
        """
        # 如果没有指定目标列，使用最后一列
        if target_column is None:
            self.target_name = self.data.columns[-1]
        else:
            self.target_name = target_column
            
        # 分离特征和目标
        features = self.data.drop(columns=[self.target_name])
        target = self.data[self.target_name]
        
        # 数据清洗
        features_cleaned = self._clean_data(features)
        target_cleaned = self._clean_target(target)
        
        # 特征工程
        features_engineered = self._feature_engineering(features_cleaned)
        
        # 数据标准化
        features_scaled = self._scale_features(features_engineered)
        
        # 合并处理后的数据
        self.processed_data = pd.concat([features_scaled, target_cleaned], axis=1)
        self.feature_names = features_scaled.columns.tolist()
        
        return self.processed_data
    
    def _clean_data(self, data):
        """
        数据清洗
        
        Args:
            data: pandas DataFrame 特征数据
            
        Returns:
            pandas.DataFrame 清洗后的数据
        """
        cleaned_data = data.copy()
        
        # 处理缺失值
        cleaned_data = self._handle_missing_values(cleaned_data)
        
        # 处理异常值
        cleaned_data = self._handle_outliers(cleaned_data)
        
        # 处理分类变量
        cleaned_data = self._encode_categorical(cleaned_data)
        
        return cleaned_data
    
    def _clean_target(self, target):
        """
        目标变量清洗
        
        Args:
            target: pandas Series 目标变量
            
        Returns:
            pandas.Series 清洗后的目标变量
        """
        # 处理缺失值
        if target.isnull().sum() > 0:
            # 对于数值型目标，使用中位数填充
            if pd.api.types.is_numeric_dtype(target):
                target = target.fillna(target.median())
            else:
                # 对于分类目标，使用众数填充
                target = target.fillna(target.mode()[0])
        
        return target
    
    def _handle_missing_values(self, data):
        """
        处理缺失值
        
        Args:
            data: pandas DataFrame
            
        Returns:
            pandas.DataFrame
        """
        # 对于每列，根据数据类型选择填充策略
        for column in data.columns:
            if data[column].isnull().sum() > 0:
                if pd.api.types.is_numeric_dtype(data[column]):
                    # 数值型使用中位数填充
                    data[column] = data[column].fillna(data[column].median())
                else:
                    # 分类型使用众数填充
                    data[column] = data[column].fillna(data[column].mode()[0])
        
        return data
    
    def _handle_outliers(self, data):
        """
        处理异常值
        
        Args:
            data: pandas DataFrame
            
        Returns:
            pandas.DataFrame
        """
        numeric_columns = data.select_dtypes(include=[np.number]).columns
        
        for column in numeric_columns:
            # 使用IQR方法检测异常值
            Q1 = data[column].quantile(0.25)
            Q3 = data[column].quantile(0.75)
            IQR = Q3 - Q1
            
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            # 将异常值替换为边界值
            data[column] = np.where(
                data[column] < lower_bound, lower_bound,
                np.where(data[column] > upper_bound, upper_bound, data[column])
            )
        
        return data
    
    def _encode_categorical(self, data):
        """
        编码分类变量
        
        Args:
            data: pandas DataFrame
            
        Returns:
            pandas.DataFrame
        """
        categorical_columns = data.select_dtypes(include=['object']).columns
        
        for column in categorical_columns:
            if column not in self.label_encoders:
                self.label_encoders[column] = LabelEncoder()
            
            # 编码分类变量
            data[column] = self.label_encoders[column].fit_transform(data[column].astype(str))
        
        return data
    
    def _feature_engineering(self, data):
        """
        特征工程
        
        Args:
            data: pandas DataFrame
            
        Returns:
            pandas.DataFrame
        """
        engineered_data = data.copy()
        
        # 创建交互特征
        numeric_columns = data.select_dtypes(include=[np.number]).columns
        if len(numeric_columns) > 1:
            # 添加数值特征的乘积特征
            for i in range(min(3, len(numeric_columns)-1)):
                for j in range(i+1, min(i+4, len(numeric_columns))):
                    col1 = numeric_columns[i]
                    col2 = numeric_columns[j]
                    engineered_data[f'{col1}_{col2}_interaction'] = data[col1] * data[col2]
        
        # 添加多项式特征（对于重要的数值特征）
        if len(numeric_columns) > 0:
            for col in numeric_columns[:3]:  # 只对前3个数值特征
                engineered_data[f'{col}_squared'] = data[col] ** 2
                engineered_data[f'{col}_cubed'] = data[col] ** 3
        
        return engineered_data
    
    def _scale_features(self, data):
        """
        特征标准化
        
        Args:
            data: pandas DataFrame
            
        Returns:
            pandas.DataFrame
        """
        if self.scaler is None:
            self.scaler = StandardScaler()
        
        numeric_columns = data.select_dtypes(include=[np.number]).columns
        
        if len(numeric_columns) > 0:
            scaled_data = self.scaler.fit_transform(data[numeric_columns])
            scaled_df = pd.DataFrame(scaled_data, columns=numeric_columns, index=data.index)
            
            # 保持非数值列不变
            non_numeric_columns = data.select_dtypes(exclude=[np.number]).columns
            if len(non_numeric_columns) > 0:
                scaled_df = pd.concat([scaled_df, data[non_numeric_columns]], axis=1)
            
            return scaled_df
        
        return data
    
    def get_feature_importance(self, target):
        """
        获取特征重要性
        
        Args:
            target: pandas Series 目标变量
            
        Returns:
            pandas.Series 特征重要性分数
        """
        if self.processed_data is None:
            raise ValueError("请先调用preprocess_data方法")
        
        # 使用互信息来评估特征重要性
        features = self.processed_data.drop(columns=[self.target_name])
        
        # 确保目标变量是数值型
        if not pd.api.types.is_numeric_dtype(target):
            target = pd.to_numeric(target, errors='coerce')
        
        # 计算互信息
        mi_scores = mutual_info_regression(features, target)
        mi_scores = pd.Series(mi_scores, index=features.columns)
        
        return mi_scores.sort_values(ascending=False)
    
    def select_features(self, target, k=10):
        """
        特征选择
        
        Args:
            target: pandas Series 目标变量
            k: int 选择的特征数量
            
        Returns:
            pandas.DataFrame 选择后的特征
        """
        if self.processed_data is None:
            raise ValueError("请先调用preprocess_data方法")
        
        features = self.processed_data.drop(columns=[self.target_name])
        
        # 使用SelectKBest进行特征选择
        selector = SelectKBest(score_func=f_regression, k=min(k, features.shape[1]))
        selected_features = selector.fit_transform(features, target)
        
        # 获取被选择的特征名称
        selected_indices = selector.get_support(indices=True)
        selected_feature_names = features.columns[selected_indices]
        
        return pd.DataFrame(selected_features, columns=selected_feature_names, index=features.index)
    
    def get_data_summary(self):
        """
        获取数据摘要信息
        
        Returns:
            dict 数据摘要
        """
        if self.processed_data is None:
            return {"error": "请先调用preprocess_data方法"}
        
        summary = {
            "shape": self.processed_data.shape,
            "columns": self.processed_data.columns.tolist(),
            "dtypes": self.processed_data.dtypes.to_dict(),
            "missing_values": self.processed_data.isnull().sum().to_dict(),
            "numeric_columns": self.processed_data.select_dtypes(include=[np.number]).columns.tolist(),
            "categorical_columns": self.processed_data.select_dtypes(include=['object']).columns.tolist(),
            "target_column": self.target_name,
            "feature_count": len(self.feature_names) if self.feature_names else 0
        }
        
        return summary
    
    def inverse_transform(self, data):
        """
        反向转换数据
        
        Args:
            data: pandas DataFrame 要转换的数据
            
        Returns:
            pandas.DataFrame 转换后的数据
        """
        if self.scaler is None:
            return data
        
        # 只转换数值列
        numeric_columns = data.select_dtypes(include=[np.number]).columns
        
        if len(numeric_columns) > 0:
            inverse_data = data.copy()
            inverse_data[numeric_columns] = self.scaler.inverse_transform(data[numeric_columns])
            return inverse_data
        
        return data