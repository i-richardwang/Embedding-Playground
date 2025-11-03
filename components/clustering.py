"""聚类演示组件 - 语义聚类和降维可视化"""

import streamlit as st
import numpy as np
import pandas as pd
from utils.embeddings import embed_texts
from utils.visualizations import plot_2d_clustering, plot_3d_clustering
from utils.data import CLUSTERING_EXAMPLES


def show_clustering_page(config: dict):
    """显示聚类和降维演示页面"""
    
    st.markdown("## 🎯 语义聚类：观察词汇的自然分组")
    st.markdown("**核心现象：意思相近的词汇在向量空间中会自然聚集**")
    
    st.info("💭 就像把朋友们放在房间里，志趣相投的人会自动走到一起。向量化技术让计算机也能「看到」这种语义关系。")
    
    st.markdown("")  # 间距
    
    # 数据选择区域 - 简化
    st.markdown("### 📚 数据集选择")
    
    dataset_options = list(CLUSTERING_EXAMPLES.keys()) + ["自定义数据"]
    example_name = st.selectbox(
        "选择数据集",
        dataset_options,
        index=0,
        label_visibility="collapsed"
    )
    
    # 自定义数据输入区域
    if example_name == "自定义数据":
        with st.container():
            st.markdown("#### ✏️ 自定义数据")
            
            custom_input = st.text_area(
                "输入词汇（格式：词汇,分类）",
                value="苹果,水果\n香蕉,水果\n橙子,水果\n猫,动物\n狗,动物\n老虎,动物\n汽车,交通工具\n飞机,交通工具\n轮船,交通工具",
                height=120,
                help="每行一个词汇，逗号分隔词汇和分类"
            )
        
        # 解析自定义输入
        try:
            lines = [line.strip() for line in custom_input.split('\n') if line.strip()]
            items = []
            categories = []
            
            for line in lines:
                if ',' in line:
                    item, category = line.split(',', 1)
                    items.append(item.strip())
                    categories.append(category.strip())
                else:
                    items.append(line.strip())
                    categories.append("未分类")
            
            if len(items) < 3:
                st.warning("⚠️ 至少需要输入3个词汇才能进行聚类分析")
                items, categories = [], []
            
            # 显示解析结果
            if items:
                st.success(f"✅ 成功解析 {len(items)} 个词汇，{len(set(categories))} 个分类")
                
                # 显示数据预览
                with st.expander("📋 数据预览", expanded=True):
                    df = pd.DataFrame({"词汇": items, "分类": categories})
                    st.dataframe(df, use_container_width=True, hide_index=True)
                    
        except Exception as e:
            st.error(f"❌ 数据解析失败：{str(e)}")
            items, categories = [], []
            
        description = f"自定义数据集，包含{len(set(categories))}个分类"
        
    else:
        # 使用预设数据
        example_data = CLUSTERING_EXAMPLES[example_name]
        items = example_data["items"]
        categories = example_data["categories"]
        description = example_data["description"]
        
        st.caption(f"📝 {description}")
    
    # 数据预览（统一显示）
    if items and len(items) >= 3:
        with st.expander("👀 查看数据详情", expanded=True):
            preview_df = pd.DataFrame({"词汇": items, "分类": categories})
            st.dataframe(preview_df, use_container_width=True, hide_index=True)
    
    # 生成聚类图
    if items and len(items) >= 3:
        if st.button("🚀 生成聚类可视化", type="primary", use_container_width=True):
            with st.spinner("🔄 向量化词汇并生成聚类图..."):
                try:
                    # 获取向量
                    vectors = embed_texts(items, config["model"], config["base_url"], config["api_key"])
                    
                    st.success(f"✅ 成功处理 {len(items)} 个词汇 ({len(vectors[0])} 维向量)")
                    
                    # 可视化选项
                    viz_tabs = st.tabs(["📊 平面图", "🔮 立体图"])
                    
                    with viz_tabs[0]:
                        fig_2d = plot_2d_clustering(vectors, items, categories, "PCA")
                        st.plotly_chart(fig_2d, use_container_width=True)
                        
                    with viz_tabs[1]:
                        fig_3d = plot_3d_clustering(vectors, items, categories, "PCA")
                        st.plotly_chart(fig_3d, use_container_width=True)
                    
                    # 聚类结果分析
                    st.markdown("#### 📈 分类统计")
                    
                    # 分类统计
                    unique_categories = list(set(categories))
                    analysis_cols = st.columns(len(unique_categories))
                    
                    for i, cat in enumerate(unique_categories):
                        cat_items = [item for item, category in zip(items, categories) if category == cat]
                        with analysis_cols[i]:
                            st.metric(cat, f"{len(cat_items)}个")
                            st.caption("、".join(cat_items))
                    
                    st.success("🎯 **观察要点**：同色点聚集 = 语义相似；异色点分离 = 概念区分")
                    
                except Exception as e:
                    st.error(f"处理失败：{str(e)}")
    else:
        st.warning("⚠️ 至少需要 3 个词汇才能进行聚类演示")
    
    st.divider()
    
    # 简化的原理说明
    with st.expander("💡 技术原理与应用", expanded=True):
        col_principle, col_app = st.columns(2)
        with col_principle:
            st.markdown("**🧠 为什么会聚类？**")
            st.markdown("""
            1. 模型学习了词汇关系
            2. 语义编码为数值特征
            3. PCA保持重要结构
            """)
        with col_app:
            st.markdown("**🚀 实际应用**")
            st.markdown("""
            - 智能搜索引擎
            - 推荐系统
            - 文档分类
            """)