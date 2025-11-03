"""向量算术组件 - 展示向量的数学运算特性"""

import streamlit as st
import numpy as np
from utils.embeddings import embed_texts, cosine_similarity  
from utils.visualizations import plot_similarity_heatmap
from utils.data import VECTOR_ARITHMETIC_EXAMPLES


def show_arithmetic_page(config: dict):
    """显示向量算术演示页面"""
    
    st.markdown("## 🧮 向量算术：探索概念关系")
    st.markdown("**核心发现：向量能通过数学运算表达抽象概念**")
    
    st.info("💭 经典案例：**国王 - 男人 + 女人 ≈ 女王**  \n这说明向量捕获了「性别」这样的抽象概念！")
    
    st.markdown("")  # 间距
    
    # 示例选择
    st.markdown("### 🧮 选择示例")
    st.caption("⚠️ 效果取决于模型质量，这里仅作概念演示")
    
    example_name = st.selectbox(
        "选择算术示例",
        list(VECTOR_ARITHMETIC_EXAMPLES.keys()),
        label_visibility="collapsed"
    )
    
    example = VECTOR_ARITHMETIC_EXAMPLES[example_name]
    a_term, b_term, c_term, expected_term = example["terms"]
    
    st.markdown("")
    
    # 执行按钮
    calculate_btn = st.button("🚀 执行计算", type="primary", use_container_width=True)
    
    # 固定采样步长
    sample_rate = 8
    
    if calculate_btn:
        with st.spinner("获取向量并计算..."):
            try:
                # 获取所有向量
                terms = [a_term, b_term, c_term, expected_term]
                vectors = embed_texts(terms, config["model"], config["base_url"], config["api_key"])
                
                # 转换为numpy数组便于计算
                vec_a = np.array(vectors[0])
                vec_b = np.array(vectors[1]) 
                vec_c = np.array(vectors[2])
                vec_expected = np.array(vectors[3])
                
                # 执行算术运算
                result_vec = vec_a - vec_b + vec_c
                
                # 计算与期望结果的相似度
                similarity = cosine_similarity(result_vec, vec_expected)
                
                # 显示结果
                st.markdown("#### 📊 计算结果")
                st.metric("与期望结果的相似度", f"{similarity:.4f}")
                
                # 结果评价
                if similarity > 0.6:
                    st.success("🎉 算术运算效果很好！")
                elif similarity > 0.3:
                    st.info("👍 算术运算有一定效果")
                else:
                    st.warning("🤔 算术运算效果不明显")
                
                # 向量热力图可视化
                st.markdown("#### 🔬 向量表示热力图")
                
                # 准备热力图数据
                labels = [f"A: {a_term}", f"B: {b_term}", f"C: {c_term}", f"期望: {expected_term}", f"A-B+C"]
                vectors_for_plot = [vec_a, vec_b, vec_c, vec_expected, result_vec]
                
                # 使用make_subplots创建多行热力图
                from plotly.subplots import make_subplots
                import plotly.graph_objects as go
                
                num_rows = len(vectors_for_plot)
                fig = make_subplots(
                    rows=num_rows, cols=1, 
                    shared_xaxes=True, 
                    vertical_spacing=0.05,
                    subplot_titles=labels
                )
                
                # 预处理：采样、归一化、统一宽度
                processed_rows = []
                max_cols = 0
                for v in vectors_for_plot:
                    row = v[::sample_rate] if sample_rate > 1 else v
                    # 归一化到0-1
                    row = (row - np.min(row)) / (np.max(row) - np.min(row) + 1e-12)
                    processed_rows.append(row)
                    max_cols = max(max_cols, row.shape[0])
                
                # 绘制每个向量的热力图
                for i, row in enumerate(processed_rows, start=1):
                    padded = np.pad(row, (0, max_cols - row.shape[0]), mode="edge")
                    fig.add_trace(
                        go.Heatmap(
                            z=[padded],
                            x=list(range(max_cols)),
                            y=[labels[i - 1]],
                            colorscale="Viridis",
                            showscale=(i == 1),  # 只在第一个显示色标
                            zsmooth="best",
                            name=labels[i - 1]
                        ),
                        row=i, col=1
                    )
                    fig.update_yaxes(showticklabels=True, ticks="", row=i, col=1)
                    fig.update_xaxes(showticklabels=(i == num_rows), row=i, col=1)
                
                fig.update_layout(
                    height=120 * num_rows + 100, 
                    title="向量表示热力图 - 观察相似的模式",
                    margin=dict(l=10, r=10, t=60, b=10)
                )
                st.plotly_chart(fig, use_container_width=True)
                
                # 解释说明
                st.caption(f"💡 观察 A-B+C 和期望结果的颜色模式 | 相似度: {similarity:.4f} | 显示维度: {max_cols}/{len(vec_a)}")
                
                # 统计信息
                with st.expander("📈 向量统计信息", expanded=True):
                    import pandas as pd
                    stats_data = []
                    for i, (label, vec) in enumerate(zip(labels, vectors_for_plot)):
                        stats_data.append({
                            "向量": label,
                            "维度": len(vec),
                            "均值": f"{np.mean(vec):.4f}",
                            "标准差": f"{np.std(vec):.4f}",
                            "最小值": f"{np.min(vec):.4f}",
                            "最大值": f"{np.max(vec):.4f}",
                        })
                    
                    stats_df = pd.DataFrame(stats_data)
                    st.dataframe(stats_df, use_container_width=True, hide_index=True)
                
            except Exception as e:
                st.error(f"计算失败：{str(e)}")
    
    
    st.divider()
    
    # 简化的原理说明
    with st.expander("💡 原理与局限", expanded=True):
        col_principle, col_limitation = st.columns(2)
        
        with col_principle:
            st.markdown("**🧠 为什么有效？**")
            st.markdown("""
            - 某些语义关系呈现线性
            - 特征被编码为特定方向
            - 运算对应特征的增减
            """)
        
        with col_limitation:
            st.markdown("**⚠️ 局限性**")
            st.markdown("""
            - 非所有关系都线性
            - 效果依赖模型质量
            - 需精心选择词汇
            """)