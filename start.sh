#!/bin/bash

# 数据预测系统启动脚本

echo "🚀 启动数据预测系统..."

# 检查虚拟环境
if [ ! -d "venv" ]; then
    echo "❌ 虚拟环境不存在，请先运行 setup.sh"
    exit 1
fi

# 激活虚拟环境
source venv/bin/activate

# 检查依赖
echo "📦 检查依赖包..."
pip check > /dev/null 2>&1
if [ $? -ne 0 ]; then
    echo "⚠️  依赖包检查失败，尝试重新安装..."
    pip install -r requirements.txt
fi

# 运行系统测试
echo "🧪 运行系统测试..."
python test_system.py
if [ $? -ne 0 ]; then
    echo "❌ 系统测试失败，请检查配置"
    exit 1
fi

# 检查是否有其他streamlit进程在运行
echo "🔍 检查现有进程..."
if pgrep -f "streamlit" > /dev/null; then
    echo "⚠️  发现现有Streamlit进程，正在停止..."
    pkill -f "streamlit"
    sleep 2
fi

# 启动应用
echo "🌐 启动Web应用..."
echo "访问地址: http://localhost:8501"
echo "按 Ctrl+C 停止应用"
echo ""

# 添加调试信息
echo "🔧 启动参数："
echo "  - 端口: 8501"
echo "  - 地址: 0.0.0.0 (允许外部访问)"
echo "  - 调试模式: 开启"
echo ""

# 启动Streamlit应用（后台运行）
echo "🌐 启动Web应用（后台运行）..."
nohup streamlit run app.py \
    --server.port=8501 \
    --server.address=0.0.0.0 \
    --server.headless=true \
    --server.fileWatcherType="none" \
    --browser.gatherUsageStats=false > streamlit.log 2>&1 &

# 等待应用启动
echo "⏳ 等待应用启动..."
sleep 10

# 检查应用是否成功启动
if curl -I http://localhost:8501 > /dev/null 2>&1; then
    echo "✅ 应用启动成功！"
    echo "🌐 访问地址: http://localhost:8501"
    echo "📋 查看日志: cat streamlit.log"
    echo "🛑 停止应用: pkill -f 'streamlit run app.py'"
else
    echo "❌ 应用启动失败，请检查日志："
    cat streamlit.log
    exit 1
fi