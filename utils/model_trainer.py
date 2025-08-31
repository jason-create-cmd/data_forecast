import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
import os
from utils.data_processor import DataProcessor
import warnings
warnings.filterwarnings('ignore')

class ModelTrainer:
    """模型训练类"""
    
    def __init__(self, data):
        """
        初始化模型训练器
        
        Args:
            data: pandas DataFrame 原始数据
        """
        self.data = data
        self.processor = DataProcessor(data)
        self.model = None
        self.model_type = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.feature_names = None
        self.target_name = None
        self.scaler = None
        self.model_results = None
        
        # 模型配置
        self.model_configs = {
            'linear_regression': {
                'model': LinearRegression(),
                'params': {
                    'fit_intercept': [True, False],
                    'positive': [False, True]  # 新版本支持的正系数约束
                }
            },
            'random_forest': {
                'model': RandomForestRegressor(random_state=42),
                'params': {
                    'n_estimators': [50, 100, 200],
                    'max_depth': [None, 10, 20],
                    'min_samples_split': [2, 5, 10],
                    'min_samples_leaf': [1, 2, 4]
                }
            },
            'gradient_boosting': {
                'model': GradientBoostingRegressor(random_state=42),
                'params': {
                    'n_estimators': [50, 100, 200],
                    'learning_rate': [0.01, 0.1, 0.2],
                    'max_depth': [3, 5, 7],
                    'min_samples_split': [2, 5, 10]
                }
            },
            'svr': {
                'model': SVR(),
                'params': {
                    'kernel': ['rbf', 'linear', 'poly'],
                    'C': [0.1, 1, 10, 100],
                    'gamma': ['scale', 'auto', 0.001, 0.01],
                    'epsilon': [0.1, 0.2, 0.5]
                }
            }
        }
    
    def prepare_data(self, test_size=0.2, random_state=42):
        """
        准备训练数据
        
        Args:
            test_size: float 测试集比例
            random_state: int 随机种子
            
        Returns:
            tuple: (X_train, X_test, y_train, y_test)
        """
        # 数据预处理
        processed_data = self.processor.preprocess_data()
        
        # 分离特征和目标
        self.target_name = self.processor.target_name
        self.feature_names = [col for col in processed_data.columns if col != self.target_name]
        
        X = processed_data[self.feature_names]
        y = processed_data[self.target_name]
        
        # 对于小数据集，调整测试集大小
        n_samples = len(X)
        if n_samples <= 20:
            # 小数据集：至少保证3个测试样本
            min_test_samples = max(3, int(n_samples * 0.2))
            test_size = min_test_samples / n_samples
        elif n_samples <= 50:
            # 中等数据集：至少保证20%的测试样本
            test_size = max(0.2, test_size)
        
        # 分割数据集
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        # 检查数据质量
        if len(self.X_train) < 2:
            raise ValueError(f"训练样本太少，只有 {len(self.X_train)} 个样本")
        
        if len(self.X_test) < 1:
            raise ValueError(f"测试样本太少，只有 {len(self.X_test)} 个样本")
        
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def train_model(self, model_type='random_forest', test_size=0.2, use_grid_search=True):
        """
        训练模型
        
        Args:
            model_type: str 模型类型
            test_size: float 测试集比例
            use_grid_search: bool 是否使用网格搜索
            
        Returns:
            dict: 训练结果
        """
        self.model_type = model_type
        
        try:
            # 准备数据
            self.prepare_data(test_size=test_size)
        except Exception as e:
            raise ValueError(f"数据准备失败: {str(e)}")
        
        # 获取模型配置
        if model_type not in self.model_configs:
            raise ValueError(f"不支持的模型类型: {model_type}")
        
        model_config = self.model_configs[model_type]
        base_model = model_config['model']
        
        # 对于线性回归，添加特殊的预处理
        if model_type == 'linear_regression':
            # 检查是否存在多重共线性问题
            try:
                corr_matrix = self.X_train.corr()
                high_corr_features = []
                for i in range(len(corr_matrix.columns)):
                    for j in range(i+1, len(corr_matrix.columns)):
                        if abs(corr_matrix.iloc[i, j]) > 0.9:
                            high_corr_features.append((corr_matrix.columns[i], corr_matrix.columns[j]))
                
                if high_corr_features:
                    print(f"警告：发现高度相关特征对，可能影响线性回归性能: {high_corr_features}")
            except:
                pass  # 如果相关性计算失败，忽略警告
        
        if use_grid_search:
            # 根据数据集大小调整网格搜索的CV折叠数
            n_train_samples = len(self.X_train)
            if n_train_samples < 5:
                cv_folds = 2
            elif n_train_samples < 10:
                cv_folds = 3
            elif n_train_samples < 20:
                cv_folds = 4
            else:
                cv_folds = 5
            
            # 对于线性回归，如果是小数据集，简化参数搜索
            if model_type == 'linear_regression' and n_train_samples < 10:
                # 小数据集使用简化参数
                simplified_params = {'fit_intercept': [True]}
                search_params = simplified_params
            else:
                search_params = model_config['params']
            
            # 使用网格搜索进行超参数调优
            grid_search = GridSearchCV(
                base_model,
                search_params,
                cv=cv_folds,
                scoring='r2',
                n_jobs=-1,
                verbose=0
            )
            
            try:
                grid_search.fit(self.X_train, self.y_train)
                self.model = grid_search.best_estimator_
                best_params = grid_search.best_params_
            except Exception as e:
                # 如果网格搜索失败，使用默认参数
                self.model = base_model
                self.model.fit(self.X_train, self.y_train)
                best_params = self.model.get_params()
                print(f"网格搜索失败，使用默认参数: {str(e)}")
            
        else:
            # 使用默认参数
            self.model = base_model
            self.model.fit(self.X_train, self.y_train)
            best_params = self.model.get_params()
        
        # 评估模型
        results = self._evaluate_model()
        results['model_type'] = model_type
        results['best_params'] = best_params
        results['feature_names'] = self.feature_names
        results['target_name'] = self.target_name
        
        self.model_results = results
        
        return results
    
    def _evaluate_model(self):
        """
        评估模型性能
        
        Returns:
            dict: 评估结果
        """
        # 预测
        y_pred = self.model.predict(self.X_test)
        
        # 计算评估指标
        mse = mean_squared_error(self.y_test, y_pred)
        mae = mean_absolute_error(self.y_test, y_pred)
        r2 = r2_score(self.y_test, y_pred)
        
        # 交叉验证 - 根据数据集大小调整CV折叠数
        n_train_samples = len(self.X_train)
        if n_train_samples < 5:
            cv_folds = 2  # 极小数据集使用2折
        elif n_train_samples < 10:
            cv_folds = 3  # 小数据集使用3折
        elif n_train_samples < 20:
            cv_folds = 4  # 中等数据集使用4折
        else:
            cv_folds = 5  # 大数据集使用5折
        
        try:
            cv_scores = cross_val_score(self.model, self.X_train, self.y_train, cv=cv_folds, scoring='r2')
            cv_mean = cv_scores.mean()
            cv_std = cv_scores.std()
        except Exception as e:
            # 如果交叉验证失败，使用训练集R2作为替代
            cv_mean = r2_score(self.y_train, self.model.predict(self.X_train))
            cv_std = 0.0
        
        results = {
            'mse': mse,
            'mae': mae,
            'r2_score': r2,
            'cv_mean': cv_mean,
            'cv_std': cv_std,
            'y_test': self.y_test,
            'y_pred': y_pred,
            'model': self.model
        }
        
        return results
    
    def get_feature_importance(self):
        """
        获取特征重要性
        
        Returns:
            pandas.Series: 特征重要性
        """
        if self.model is None:
            raise ValueError("请先训练模型")
        
        # 检查模型是否有feature_importances_属性
        if hasattr(self.model, 'feature_importances_'):
            importance = pd.Series(
                self.model.feature_importances_,
                index=self.feature_names
            )
            return importance.sort_values(ascending=False)
        
        # 对于线性模型，使用系数的绝对值
        elif hasattr(self.model, 'coef_'):
            if len(self.model.coef_.shape) == 1:
                coef = self.model.coef_
            else:
                coef = self.model.coef_[0]  # 多输出情况
            
            importance = pd.Series(
                np.abs(coef),
                index=self.feature_names
            )
            return importance.sort_values(ascending=False)
        
        else:
            # 对于不支持特征重要性的模型，使用排列重要性
            return self._calculate_permutation_importance()
    
    def _calculate_permutation_importance(self):
        """
        计算排列重要性
        
        Returns:
            pandas.Series: 排列重要性
        """
        baseline_score = r2_score(self.y_test, self.model.predict(self.X_test))
        importance_scores = []
        
        for i, feature in enumerate(self.feature_names):
            # 复制测试数据
            X_test_permuted = self.X_test.copy()
            
            # 随机排列当前特征
            X_test_permuted.iloc[:, i] = np.random.permutation(X_test_permuted.iloc[:, i])
            
            # 计算排列后的得分
            permuted_score = r2_score(self.y_test, self.model.predict(X_test_permuted))
            
            # 重要性是基线得分减去排列后得分
            importance = baseline_score - permuted_score
            importance_scores.append(importance)
        
        return pd.Series(importance_scores, index=self.feature_names).sort_values(ascending=False)
    
    def compare_models(self, test_size=0.2):
        """
        比较不同模型的性能
        
        Args:
            test_size: float 测试集比例
            
        Returns:
            pandas.DataFrame: 模型比较结果
        """
        results = []
        
        for model_type in self.model_configs.keys():
            try:
                # 训练模型
                model_results = self.train_model(model_type, test_size=test_size, use_grid_search=False)
                
                results.append({
                    'Model': model_type,
                    'R² Score': model_results['r2_score'],
                    'MSE': model_results['mse'],
                    'MAE': model_results['mae'],
                    'CV Mean': model_results['cv_mean'],
                    'CV Std': model_results['cv_std']
                })
                
            except Exception as e:
                print(f"训练模型 {model_type} 时出错: {str(e)}")
        
        return pd.DataFrame(results)
    
    def save_model(self, filepath):
        """
        保存模型
        
        Args:
            filepath: str 保存路径
        """
        if self.model is None:
            raise ValueError("请先训练模型")
        
        # 创建保存目录
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        # 保存模型和相关信息
        model_data = {
            'model': self.model,
            'model_type': self.model_type,
            'feature_names': self.feature_names,
            'target_name': self.target_name,
            'scaler': self.processor.scaler,
            'label_encoders': self.processor.label_encoders,
            'model_results': self.model_results
        }
        
        joblib.dump(model_data, filepath)
        print(f"模型已保存到: {filepath}")
    
    def load_model(self, filepath):
        """
        加载模型
        
        Args:
            filepath: str 模型路径
            
        Returns:
            dict: 模型数据
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"模型文件不存在: {filepath}")
        
        model_data = joblib.load(filepath)
        
        self.model = model_data['model']
        self.model_type = model_data['model_type']
        self.feature_names = model_data['feature_names']
        self.target_name = model_data['target_name']
        self.processor.scaler = model_data['scaler']
        self.processor.label_encoders = model_data['label_encoders']
        self.model_results = model_data['model_results']
        
        return model_data
    
    def predict(self, X):
        """
        使用训练好的模型进行预测
        
        Args:
            X: pandas DataFrame 输入数据
            
        Returns:
            numpy.ndarray: 预测结果
        """
        if self.model is None:
            raise ValueError("请先训练模型")
        
        # 确保输入数据具有正确的特征
        if set(X.columns) != set(self.feature_names):
            raise ValueError(f"输入数据特征不匹配。期望: {self.feature_names}, 实际: {X.columns.tolist()}")
        
        # 重新排列列顺序
        X = X[self.feature_names]
        
        # 进行预测
        predictions = self.model.predict(X)
        
        return predictions
    
    def get_model_summary(self):
        """
        获取模型摘要信息
        
        Returns:
            dict: 模型摘要
        """
        if self.model is None:
            return {"error": "请先训练模型"}
        
        summary = {
            "model_type": self.model_type,
            "feature_count": len(self.feature_names),
            "target_name": self.target_name,
            "training_samples": len(self.X_train) if self.X_train is not None else 0,
            "test_samples": len(self.X_test) if self.X_test is not None else 0,
            "model_parameters": self.model.get_params(),
            "performance_metrics": {
                "r2_score": self.model_results['r2_score'] if self.model_results else None,
                "mse": self.model_results['mse'] if self.model_results else None,
                "mae": self.model_results['mae'] if self.model_results else None,
                "cv_mean": self.model_results['cv_mean'] if self.model_results else None,
                "cv_std": self.model_results['cv_std'] if self.model_results else None
            }
        }
        
        return summary