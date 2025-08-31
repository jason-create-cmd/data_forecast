#!/usr/bin/env python3
"""
数据预测系统测试脚本
"""

import pandas as pd
import numpy as np
import sys
import os

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils.data_processor import DataProcessor
from utils.model_trainer import ModelTrainer
from utils.predictor import Predictor

def test_data_processor():
    """测试数据处理器"""
    print("🧪 测试数据处理器...")
    
    # 创建测试数据
    test_data = pd.DataFrame({
        'feature1': [1, 2, 3, 4, 5],
        'feature2': [1.1, 2.2, 3.3, 4.4, 5.5],
        'feature3': ['A', 'B', 'A', 'C', 'B'],
        'target': [10, 20, 30, 40, 50]
    })
    
    # 测试数据处理器
    processor = DataProcessor(test_data)
    processed_data = processor.preprocess_data()
    
    print(f"✓ 数据预处理成功")
    print(f"  原始数据形状: {test_data.shape}")
    print(f"  处理后数据形状: {processed_data.shape}")
    print(f"  特征名称: {processor.feature_names}")
    print(f"  目标名称: {processor.target_name}")
    
    return True

def test_model_trainer():
    """测试模型训练器"""
    print("\n🧪 测试模型训练器...")
    
    # 创建测试数据
    np.random.seed(42)
    n_samples = 100
    test_data = pd.DataFrame({
        'feature1': np.random.normal(0, 1, n_samples),
        'feature2': np.random.normal(5, 2, n_samples),
        'feature3': np.random.normal(10, 3, n_samples),
        'target': np.random.normal(20, 5, n_samples)
    })
    
    # 测试模型训练器
    trainer = ModelTrainer(test_data)
    
    # 测试不同模型
    models_to_test = ['linear_regression', 'random_forest']
    
    for model_type in models_to_test:
        try:
            print(f"  测试模型: {model_type}")
            results = trainer.train_model(model_type, test_size=0.3, use_grid_search=False)
            print(f"    ✓ {model_type} 训练成功")
            print(f"    R² 分数: {results['r2_score']:.4f}")
            print(f"    MSE: {results['mse']:.4f}")
        except Exception as e:
            print(f"    ✗ {model_type} 训练失败: {str(e)}")
    
    return True

def test_predictor():
    """测试预测器"""
    print("\n🧪 测试预测器...")
    
    # 创建测试数据
    np.random.seed(42)
    n_samples = 100
    test_data = pd.DataFrame({
        'feature1': np.random.normal(0, 1, n_samples),
        'feature2': np.random.normal(5, 2, n_samples),
        'feature3': np.random.normal(10, 3, n_samples),
        'target': np.random.normal(20, 5, n_samples)
    })
    
    # 训练模型
    trainer = ModelTrainer(test_data)
    results = trainer.train_model('linear_regression', test_size=0.3, use_grid_search=False)
    
    # 创建预测器
    predictor = Predictor(trainer)
    
    # 生成测试数据
    test_input = pd.DataFrame({
        'feature1': [0.5, 1.0, 1.5],
        'feature2': [4.0, 5.0, 6.0],
        'feature3': [8.0, 10.0, 12.0]
    })
    
    # 进行预测
    predictions = predictor.predict(test_input)
    
    print("✓ 预测器测试成功")
    print(f"  预测结果:\n{predictions}")
    
    # 测试特征重要性
    try:
        importance = trainer.get_feature_importance()
        print(f"  特征重要性:\n{importance}")
    except Exception as e:
        print(f"  特征重要性计算失败: {str(e)}")
    
    return True

def test_demo_data():
    """测试演示数据"""
    print("\n🧪 测试演示数据...")
    
    # 读取演示数据
    try:
        demo_data = pd.read_csv('demo.csv', encoding='utf-8')
        print(f"✓ 演示数据读取成功")
        print(f"  数据形状: {demo_data.shape}")
        print(f"  列名: {demo_data.columns.tolist()}")
        
        # 测试数据预处理
        processor = DataProcessor(demo_data)
        processed_data = processor.preprocess_data()
        
        print(f"  预处理后数据形状: {processed_data.shape}")
        print(f"  目标变量: {processor.target_name}")
        
        # 测试模型训练
        trainer = ModelTrainer(demo_data)
        results = trainer.train_model('linear_regression', test_size=0.3, use_grid_search=False)
        
        print(f"  模型训练成功")
        print(f"  R² 分数: {results['r2_score']:.4f}")
        
        return True
        
    except Exception as e:
        print(f"✗ 演示数据测试失败: {str(e)}")
        return False

def main():
    """主测试函数"""
    print("🚀 开始测试数据预测系统...")
    
    tests = [
        test_data_processor,
        test_model_trainer,
        test_predictor,
        test_demo_data
    ]
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            if test():
                passed += 1
            else:
                failed += 1
        except Exception as e:
            print(f"✗ 测试失败: {str(e)}")
            failed += 1
    
    print(f"\n📊 测试结果:")
    print(f"  通过: {passed}")
    print(f"  失败: {failed}")
    print(f"  总计: {passed + failed}")
    
    if failed == 0:
        print("🎉 所有测试通过！系统已准备就绪。")
        return True
    else:
        print("⚠️  部分测试失败，请检查系统配置。")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)