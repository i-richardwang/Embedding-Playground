"""相似度演示组件 - 直观理解余弦相似度"""

import streamlit as st
import numpy as np
from utils.visualizations import plot_cosine_similarity_demo
from utils.data import get_sample_vectors_2d, calculate_cosine_similarity


def show_similarity_page():
    """显示相似度概念演示页面"""
    
    st.markdown("## 📐 理解相似度：向量的夹角")
    st.markdown("**核心思想：向量间的角度决定相似程度**")
    
    col_concept1, col_concept2, col_concept3 = st.columns(3)
    with col_concept1:
        st.info("🎯 **角度小**\n相似度高 (接近1)")
    with col_concept2:
        st.info("🤝 **垂直**\n无关联 (相似度=0)")
    with col_concept3:
        st.info("↔️ **相反**\n语义相反 (接近-1)")
    
    st.markdown("")  # 间距
    
    # 快捷示例按钮
    st.markdown("### 🎮 交互演示")
    st.caption("选择预设示例或自由调整向量，观察夹角和相似度变化")
    
    examples = get_sample_vectors_2d()
    example_names = list(examples.keys())
    
    # 初始化状态
    if "ax" not in st.session_state:
        st.session_state.ax = 3
    if "ay" not in st.session_state:
        st.session_state.ay = 2
    if "bx" not in st.session_state:
        st.session_state.bx = 4
    if "by" not in st.session_state:
        st.session_state.by = 3

    def load_example(name):
        data = examples[name]
        st.session_state.ax = int(data["v1"][0])
        st.session_state.ay = int(data["v1"][1])
        st.session_state.bx = int(data["v2"][0])
        st.session_state.by = int(data["v2"][1])

    # 示例按钮
    cols = st.columns(len(example_names))
    for i, name in enumerate(example_names):
        with cols[i]:
            if st.button(f"📝 {name}", use_container_width=True):
                load_example(name)
    
    # 参数控制和可视化并排
    control_col, visual_col = st.columns([1, 2])

    with control_col:
        st.markdown("**🔧 调整向量**")
        
        # 向量A
        st.markdown("**向量 A (蓝色)**")
        col_ax, col_ay = st.columns(2)
        with col_ax:
            st.slider("X", -5, 5, step=1, key="ax", label_visibility="collapsed")
        with col_ay:
            st.slider("Y", -5, 5, step=1, key="ay", label_visibility="collapsed")
        st.caption(f"A = ({st.session_state.ax}, {st.session_state.ay})")
        
        # 向量B
        st.markdown("**向量 B (红色)**") 
        col_bx, col_by = st.columns(2)
        with col_bx:
            st.slider("X", -5, 5, step=1, key="bx", label_visibility="collapsed")
        with col_by:
            st.slider("Y", -5, 5, step=1, key="by", label_visibility="collapsed")
        st.caption(f"B = ({st.session_state.bx}, {st.session_state.by})")
        
        st.markdown("")
        
        # 重置按钮 - 使用删除 session_state 的方式
        if st.button("🔄 重置", use_container_width=True):
            # 删除 session_state 中的值，下次会使用默认值
            for key in ['ax', 'ay', 'bx', 'by']:
                if key in st.session_state:
                    del st.session_state[key]
            st.rerun()

    with visual_col:
        # 计算当前相似度和角度
        v1 = np.array([st.session_state.ax, st.session_state.ay])
        v2 = np.array([st.session_state.bx, st.session_state.by])
        similarity = calculate_cosine_similarity(v1, v2)
        angle = np.degrees(np.arccos(np.clip(similarity, -1, 1)))

        # 指标显示
        metric_col1, metric_col2 = st.columns(2)
        with metric_col1:
            color = "normal"
            if similarity > 0.7:
                color = "normal"
            elif similarity > 0.4:
                color = "normal" 
            else:
                color = "inverse"
            st.metric("余弦相似度", f"{similarity:.3f}")
            
        with metric_col2:
            st.metric("夹角", f"{angle:.1f}°")

        # 可视化图表
        fig = plot_cosine_similarity_demo(v1, v2, similarity)
        st.plotly_chart(fig, use_container_width=True)
        
        # 实时解释
        if similarity > 0.8:
            st.success("🎯 **高度相似** - 向量指向相近方向")
        elif similarity > 0.5:
            st.info("👍 **中等相似** - 有一定关联")
        elif similarity > 0.1:
            st.warning("🤔 **相似度较低** - 关联较弱")
        elif similarity > -0.1:
            st.info("⊥ **接近垂直** - 基本无关联")
        else:
            st.error("↔️ **负相关** - 语义相反方向")

    st.divider()
    
    # 知识要点 - 更简洁
    with st.expander("💡 关键知识点", expanded=True):
        col_tips, col_qa = st.columns(2)
        
        with col_tips:
            st.markdown("**📚 相似度区间**")
            st.markdown("""
            - **0.8-1.0**：🎯 高度相似
            - **0.5-0.8**：👍 中等相似  
            - **0.1-0.5**：🤔 较弱相似
            - **-0.1-0.1**：😐 基本无关
            - **-1.0至-0.1**：↔️ 负相关
            """)
        
        with col_qa:
            st.markdown("**🤔 思考题**")
            st.markdown("""
            - 为什么用角度而不是距离？
            - 向量长度影响相似度吗？
            - 什么情况下相似度为负？
            
            💡 提示：余弦相似度只看方向
            """)