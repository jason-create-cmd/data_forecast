#!/bin/bash

# 数据预测系统设置脚本

echo "🔧 设置数据预测系统..."

# 检查Python版本
python_version=$(python3 --version 2>&1 | grep -o '[0-9]\+\.[0-9]\+')
required_version="3.8"

if [ "$(printf '%s\n' "$required_version" "$python_version" | sort -V | head -n1)" != "$required_version" ]; then
    echo "❌ 需要Python 3.8或更高版本，当前版本: $python_version"
    exit 1
fi

echo "✅ Python版本检查通过: $python_version"

# 创建虚拟环境
if [ ! -d "venv" ]; then
    echo "📦 创建虚拟环境..."
    python3 -m venv venv
    if [ $? -ne 0 ]; then
        echo "❌ 虚拟环境创建失败"
        exit 1
    fi
    echo "✅ 虚拟环境创建成功"
else
    echo "✅ 虚拟环境已存在"
fi

# 激活虚拟环境
echo "🔄 激活虚拟环境..."
source venv/bin/activate

# 升级pip
echo "⬆️  升级pip..."
pip install --upgrade pip

# 安装依赖
echo "📚 安装依赖包..."
pip install -r requirements.txt
if [ $? -ne 0 ]; then
    echo "❌ 依赖包安装失败"
    exit 1
fi
echo "✅ 依赖包安装成功"

# 创建必要目录
echo "📁 创建目录结构..."
mkdir -p models data tests
echo "✅ 目录结构创建成功"

# 运行系统测试
echo "🧪 运行系统测试..."
python test_system.py
if [ $? -ne 0 ]; then
    echo "❌ 系统测试失败"
    exit 1
fi
echo "✅ 系统测试通过"

echo "🎉 系统设置完成！"
echo ""
echo "使用方法："
echo "1. 启动系统: ./start.sh"
echo "2. 直接运行: streamlit run app.py"
echo "3. 运行测试: python test_system.py"
echo ""
echo "🌐 访问地址: http://localhost:8501"