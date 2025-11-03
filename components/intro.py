"""基础介绍页面 - 什么是Embedding"""

import streamlit as st
import numpy as np
from utils.embeddings import embed_text, get_config
from utils.visualizations import plot_cosine_similarity_demo
from utils.data import calculate_cosine_similarity


def show_intro_page(config: dict):
    """显示Embedding基础介绍页面"""
    
    # 清晰的概念介绍
    st.markdown("## 💡 什么是文本向量化？")
    st.markdown("**将文字转换成数字向量，让计算机理解语义关系**")
    
    st.info("💭 比如：计算机如何理解「苹果」和「水果」的关系？传统方法只能精确匹配文字，而向量化技术能将词语含义编码为数字，让机器真正「理解」语义关联。")
    
    st.markdown("")  # 间距
    
    # 体验区域 - 更突出
    st.markdown("### 🔍 动手试试")
    st.caption("选择示例或输入自定义词语，看看它们的语义相似度")
    col_a, col_b, col_c = st.columns(3)
    
    # 使用session state管理
    if "intro_text1" not in st.session_state:
        st.session_state.intro_text1 = "苹果"
    if "intro_text2" not in st.session_state:
        st.session_state.intro_text2 = "水果"
    
    def set_example(word1, word2):
        st.session_state.intro_text1 = word1
        st.session_state.intro_text2 = word2
    
    with col_a:
        if st.button("👑 国王 vs 女王", use_container_width=True):
            set_example("国王", "女王")
    with col_b:
        if st.button("🚗 汽车 vs 卡车", use_container_width=True):
            set_example("汽车", "卡车")
    with col_c:
        if st.button("🍎 苹果 vs 镍铬", use_container_width=True):
            set_example("苹果", "镍铬")

    # 输入区域
    input_col1, input_col2, button_col = st.columns([2, 2, 1])
    with input_col1:
        text1 = st.text_input("词语 1", key="intro_text1", label_visibility="collapsed", placeholder="输入第一个词语")
    with input_col2:
        text2 = st.text_input("词语 2", key="intro_text2", label_visibility="collapsed", placeholder="输入第二个词语")
    with button_col:
        calculate_btn = st.button("计算相似度", type="primary", use_container_width=True)
        
    # 计算和结果展示
    if calculate_btn and text1 and text2:
        with st.spinner("🔄 计算中..."):
            try:
                vec1 = embed_text(text1, config["model"], config["base_url"], config["api_key"])
                vec2 = embed_text(text2, config["model"], config["base_url"], config["api_key"])
                similarity = calculate_cosine_similarity(vec1, vec2)
                
                # 结果展示 - 更醒目
                st.markdown("#### 📊 计算结果")
                metric_col1, metric_col2 = st.columns(2)
                with metric_col1:
                    st.metric("相似度评分", f"{similarity:.3f}")
                with metric_col2:
                    st.metric("向量维度", f"{len(vec1)}")
                
                # 语义解释
                if similarity > 0.7:
                    st.success(f"🎯 **{text1}** 和 **{text2}** 语义关系很强")
                elif similarity > 0.4:
                    st.info(f"👍 **{text1}** 和 **{text2}** 有一定语义关联")
                else:
                    st.warning(f"🤔 **{text1}** 和 **{text2}** 语义关联较弱")
                    
            except Exception as e:
                st.error(f"❌ 计算失败：{str(e)}")
    
    elif calculate_btn:
        st.warning("⚠️ 请输入两个词语")
    
    st.divider()
    
    # 技术细节 - 简化并折叠
    col_detail1, col_detail2 = st.columns(2)
    with col_detail1:
        with st.expander("📚 相似度评分标准", expanded=True):
            st.markdown("""
            - **0.7-1.0**：语义关系很强  
            - **0.4-0.7**：有一定关联  
            - **0.0-0.4**：关联较弱  
            - **负数**：语义相反
            
            💡 基于向量夹角计算，角度越小相似度越高
            """)
    
    with col_detail2:
        with st.expander("🔧 技术参数", expanded=True):
            st.markdown(f"""
            **模型**: `{config.get("model", "未知")}`
            
            **流程**: 文本 → 神经网络 → 向量 → 相似度
            """)