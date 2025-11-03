"""
Embedding Playground - 文本向量化可视化与交互演示

重构版本：更简洁的代码结构，更好的学习路径，更清晰的概念解释
"""

import streamlit as st
from utils.embeddings import get_config
from components.intro import show_intro_page
from components.similarity import show_similarity_page  
from components.clustering import show_clustering_page
from components.arithmetic import show_arithmetic_page
from components.retrieval import show_retrieval_page


# 页面配置
st.set_page_config(
    page_title="Embedding Playground", 
    page_icon="🧠"
)


def check_config():
    """读取配置（不在界面显示缺失提示）"""
    return get_config()


def show_homepage():
    """显示主页"""
    st.title("🧠 Embedding Playground")
    st.caption("文本向量化技术交互演示")
    
    st.markdown("")
    
    # 简洁的介绍卡片
    col1, col2, col3 = st.columns(3)
    with col1:
        st.info("🎯 **可视化展示**\n直观看到向量化的效果")
    with col2:
        st.info("🚀 **交互体验**\n动手调整参数看变化")
    with col3:
        st.info("💡 **实际应用**\n了解如何用在真实场景")
    
    st.markdown("---")
    
    # 内容介绍
    st.markdown("## 📚 演示模块")
    
    # 模块卡片 - 紧凑布局
    modules = [
        ("🌟 基础概念", "什么是文本向量化，词语相似度怎么计算"),
        ("📐 相似度演示", "2D 向量可视化，理解余弦相似度的含义"),
        ("🎯 语义聚类", "相似词汇在向量空间中的分布规律"),
        ("🧮 向量算术", "向量运算与语义关系的对应"),
        ("🔍 智能检索", "基于语义的文档检索演示（RAG 应用）")
    ]
    
    for title, desc in modules:
        st.markdown(f"**{title}** · {desc}")
    
    st.markdown("---")
    
    st.info("👈 从左侧边栏选择任意模块开始体验")
    
    st.markdown("")
    
    # 技术说明
    with st.expander("💡 项目信息", expanded=True):
        st.markdown("""
        可视化了解 Embedding 原理的演示应用。
        
        **技术实现**：
        - Streamlit - 交互界面
        - OpenAI Compatible API - 向量生成
        - Plotly - 图表可视化
        
        **开源协议**：MIT License
        """)


def page_home():
    """HomePage 页面函数"""
    config = check_config()
    show_homepage()


def page_intro():
    """基础概念页面函数"""
    config = check_config()
    show_intro_page(config)


def page_similarity():
    """相似度演示页面函数"""
    show_similarity_page()


def page_clustering():
    """语义聚类页面函数"""
    config = check_config()
    show_clustering_page(config)


def page_arithmetic():
    """向量算术页面函数"""
    config = check_config()
    show_arithmetic_page(config)


def page_retrieval():
    """智能检索页面函数"""
    config = check_config()
    show_retrieval_page(config)


def main():
    """主应用逻辑"""
    
    # 定义页面
    pages = [
        st.Page(page_home, title="HomePage", icon="🏠"),
        st.Page(page_intro, title="基础概念", icon="🌟"),
        st.Page(page_similarity, title="相似度演示", icon="📐"),
        st.Page(page_clustering, title="语义聚类", icon="🎯"),
        st.Page(page_arithmetic, title="向量算术", icon="🧮"),
        st.Page(page_retrieval, title="智能检索", icon="🔍"),
    ]
    
    # 创建导航
    pg = st.navigation(pages)
    
    # 运行选中的页面
    pg.run()


if __name__ == "__main__":
    main()