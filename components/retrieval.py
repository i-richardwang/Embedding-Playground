"""RAG检索演示组件 - 实际应用场景展示"""

import streamlit as st
import numpy as np
import pandas as pd
from utils.embeddings import embed_text, embed_texts
from utils.visualizations import plot_similarity_scores
from utils.data import HR_DOCUMENTS, SAMPLE_QUERIES


def show_retrieval_page(config: dict):
    """显示RAG检索演示页面"""
    
    st.markdown("## 🔍 智能检索：理解意图而非匹配关键词")
    st.markdown("**实际应用：基于语义的智能文档检索**")
    
    st.info("💭 与传统关键词搜索不同，语义搜索能理解问题「意图」，即使用词不完全一致！")
    
    st.markdown("")  # 间距
    
    # 数据库展示
    st.markdown("### 📚 知识库")
    
    # 简洁的文档列表 - 一行展示
    doc_titles = [doc['title'] for doc in HR_DOCUMENTS]
    st.markdown(f"包含 {len(HR_DOCUMENTS)} 个文档：" + " · ".join(doc_titles))
    
    with st.expander("📄 查看完整文档"):
        for i, doc in enumerate(HR_DOCUMENTS, 1):
            st.markdown(f"**{i}. {doc['title']}**")
            st.markdown(doc['content'])
            if i < len(HR_DOCUMENTS):
                st.markdown("")
    
    # 搜索界面
    st.markdown("### 🔍 搜索测试")
    st.caption("选择示例问题或输入自定义查询")
    
    # 快速示例按钮
    example_cols = st.columns(len(SAMPLE_QUERIES))
    
    # 初始化查询
    if "retrieval_query" not in st.session_state:
        st.session_state.retrieval_query = SAMPLE_QUERIES[0]
    
    for i, sample_query in enumerate(SAMPLE_QUERIES):
        with example_cols[i]:
            if st.button(f"📝 {sample_query[:8]}...", use_container_width=True, help=sample_query):
                st.session_state.retrieval_query = sample_query
    
    # 查询输入区域
    query_col1, query_col2, search_col = st.columns([4, 1, 1])
    
    with query_col1:
        query = st.text_input(
            "输入你的问题",
            key="retrieval_query",
            placeholder="或者手动输入自定义问题...",
            label_visibility="collapsed"
        )
    
    with query_col2:
        top_k = st.selectbox("结果数", [3, 5, len(HR_DOCUMENTS)], index=0, label_visibility="collapsed")
    
    with search_col:
        search_btn = st.button("🔍 搜索", type="primary", use_container_width=True)
    
    if search_btn and query:
        with st.spinner("搜索中..."):
            try:
                # 获取文档向量
                doc_contents = [doc['content'] for doc in HR_DOCUMENTS]
                doc_vectors = embed_texts(doc_contents, config["model"], config["base_url"], config["api_key"])
                
                # 获取查询向量
                query_vector = embed_text(query, config["model"], config["base_url"], config["api_key"])
                
                # 计算相似度
                similarities = []
                for doc_vec in doc_vectors:
                    similarity = np.dot(query_vector, doc_vec) / (
                        np.linalg.norm(query_vector) * np.linalg.norm(doc_vec) + 1e-8
                    )
                    similarities.append(float(similarity))
                
                # 排序并获取top-k结果
                doc_titles = [doc['title'] for doc in HR_DOCUMENTS]
                ranked_results = sorted(
                    zip(doc_titles, HR_DOCUMENTS, similarities),
                    key=lambda x: x[2], 
                    reverse=True
                )
                
                # 可视化结果
                st.markdown("#### 📊 相似度分布")
                fig = plot_similarity_scores(query, doc_titles, similarities, top_k)
                st.plotly_chart(fig, use_container_width=True)
                
                # 展示详细结果
                st.markdown(f"#### 📋 Top {top_k} 结果")
                
                for i, (title, doc, sim) in enumerate(ranked_results[:top_k]):
                    st.markdown(f"{i+1}. **{title}** (相似度: {sim:.3f})")
                    st.markdown(doc['content'])
                    st.markdown("")
                
                # 对比传统搜索
                with st.expander("🆚 与传统搜索对比", expanded=True):
                    # 简单的关键词匹配对比
                    keyword_matches = []
                    query_words = set(query.lower().split())
                    
                    for doc in HR_DOCUMENTS:
                        content_words = set(doc['content'].lower().split())
                        overlap = len(query_words & content_words)
                        keyword_matches.append(overlap)
                    
                    # 创建对比表格
                    comparison_data = []
                    for i, (title, _, sim) in enumerate(ranked_results[:top_k]):
                        comparison_data.append({
                            "文档": title,
                            "语义相似度": f"{sim:.3f}",
                            "关键词重叠": f"{keyword_matches[i]}词"
                        })
                    
                    comp_df = pd.DataFrame(comparison_data)
                    st.dataframe(comp_df, use_container_width=True, hide_index=True)
                    
                    st.caption("💡 语义搜索即使关键词重叠少，也能找到相关内容")
                
            except Exception as e:
                st.error(f"❗ 搜索失败：{str(e)}")
                st.info("📝 请检查网络连接和API配置")
    
    elif search_btn:
        st.warning("⚠️ 请输入查询问题")
    
    st.divider()
    
    # 简化的技术说明
    st.markdown("### 🔧 工作原理")
    
    # 工作流程
    flow_col1, flow_col2, flow_col3, flow_col4 = st.columns(4)
    
    with flow_col1:
        st.info("**1. 文档向量化**\n转换所有文档")
    with flow_col2:
        st.info("**2. 问题向量化**\n转换用户问题")
    with flow_col3:
        st.info("**3. 相似度计算**\n计算语义相似度")
    with flow_col4:
        st.info("**4. 排序返回**\n返回最相关结果")
    
    # 优势和应用
    with st.expander("💡 优势与应用", expanded=True):
        advantage_col, application_col = st.columns(2)
        
        with advantage_col:
            st.markdown("**✨ 核心优势**")
            st.markdown("""
            - 理解意图非字面匹配
            - 同义词友好
            - 精度和体验更好
            """)
        
        with application_col:
            st.markdown("**💼 应用场景**")
            st.markdown("""
            - 智能客服系统
            - 企业知识库
            - 文档问答
            """)