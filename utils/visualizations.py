"""可视化工具模块 - 简化和标准化各种图表"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.decomposition import PCA
import streamlit as st


def plot_similarity_heatmap(vectors: list, labels: list, max_display_dims: int = 100) -> go.Figure:
    """绘制简化的向量相似度热力图"""
    # 简化：只显示前N个维度，使用单一热力图而非复杂的subplots
    fig = go.Figure()
    
    for i, (vec, label) in enumerate(zip(vectors, labels)):
        vec_array = np.array(vec)
        # 只取前max_display_dims个维度
        display_vec = vec_array[:max_display_dims] if len(vec_array) > max_display_dims else vec_array
        # 归一化到0-1
        normalized = (display_vec - np.min(display_vec)) / (np.max(display_vec) - np.min(display_vec) + 1e-8)
        
        fig.add_trace(go.Heatmap(
            z=[normalized],
            y=[label],
            colorscale='Viridis',
            showscale=(i == 0),  # 只为第一个显示色标
            name=label
        ))
    
    fig.update_layout(
        title="向量表示热力图（前{}维）".format(max_display_dims),
        height=150 * len(vectors),
        margin=dict(l=120, r=10, t=40, b=10)
    )
    
    return fig


def plot_2d_clustering(vectors: list, labels: list, categories: list, method: str = "PCA") -> go.Figure:
    """绘制2D聚类图 - 使用PCA降维"""
    X = np.array(vectors)
    
    # 只使用PCA降维，移除t-SNE选项
    reducer = PCA(n_components=2, random_state=42)
    X_2d = reducer.fit_transform(X)
    
    # 显示主成分贡献度
    explained_variance = reducer.explained_variance_ratio_
    
    df = pd.DataFrame({
        'x': X_2d[:, 0],
        'y': X_2d[:, 1], 
        'label': labels,
        'category': categories
    })
    
    fig = px.scatter(
        df, x='x', y='y', 
        color='category',
        text='label',
        title=f"PCA 二维投影 - 语义聚类效果<br><sub>PC1解释{explained_variance[0]:.1%}方差，PC2解释{explained_variance[1]:.1%}方差</sub>"
    )
    
    fig.update_traces(
        textposition="top center",
        marker=dict(size=10)
    )
    
    return fig


def plot_3d_clustering(vectors: list, labels: list, categories: list, method: str = "PCA") -> go.Figure:
    """绘制3D聚类图 - 使用PCA降维"""
    X = np.array(vectors)
    
    # 只使用PCA降维，移除t-SNE选项
    reducer = PCA(n_components=3, random_state=42)
    X_3d = reducer.fit_transform(X)
    
    # 显示主成分贡献度
    explained_variance = reducer.explained_variance_ratio_
    total_variance = sum(explained_variance)
    
    df = pd.DataFrame({
        'x': X_3d[:, 0],
        'y': X_3d[:, 1],
        'z': X_3d[:, 2],
        'label': labels,
        'category': categories
    })
    
    fig = px.scatter_3d(
        df, x='x', y='y', z='z',
        color='category', 
        text='label',
        title=f"PCA 三维投影 - 语义聚类效果<br><sub>前3个主成分解释{total_variance:.1%}的数据方差</sub>"
    )
    
    return fig


def plot_similarity_scores(query: str, documents: list, scores: list, top_k: int = 5) -> go.Figure:
    """绘制相似度评分柱状图"""
    # 按分数排序
    sorted_data = sorted(zip(documents, scores), key=lambda x: x[1], reverse=True)
    docs, scores = zip(*sorted_data)
    
    # 只显示前top_k个结果
    docs = docs[:top_k]
    scores = scores[:top_k]
    
    fig = go.Figure(data=[
        go.Bar(
            y=docs,
            x=scores,
            orientation='h',
            text=[f'{score:.3f}' for score in scores],
            textposition='inside'
        )
    ])
    
    fig.update_layout(
        title=f'检索结果相似度排序 (Top {top_k})',
        xaxis_title='余弦相似度',
        height=max(300, 60 * len(docs)),
        margin=dict(l=150, r=10, t=40, b=10)
    )
    
    return fig


def plot_cosine_similarity_demo(v1: np.ndarray, v2: np.ndarray, similarity: float) -> go.Figure:
    """绘制余弦相似度几何直觉图 - 简化版本"""
    # 简化：只用2D演示，更容易理解
    fig = go.Figure()
    
    # 添加原点到向量的线
    fig.add_trace(go.Scatter(
        x=[0, v1[0]], y=[0, v1[1]],
        mode='lines+markers',
        line=dict(color='blue', width=3),
        marker=dict(size=8),
        name='向量A'
    ))
    
    fig.add_trace(go.Scatter(
        x=[0, v2[0]], y=[0, v2[1]],
        mode='lines+markers', 
        line=dict(color='red', width=3),
        marker=dict(size=8),
        name='向量B'
    ))
    
    # 添加标注
    fig.add_annotation(
        x=v1[0], y=v1[1],
        text="A",
        showarrow=False,
        font=dict(size=16, color='blue')
    )
    
    fig.add_annotation(
        x=v2[0], y=v2[1], 
        text="B",
        showarrow=False,
        font=dict(size=16, color='red')
    )
    
    fig.update_layout(
        title=f'余弦相似度: {similarity:.3f}',
        xaxis_title='X',
        yaxis_title='Y',
        height=400,
        showlegend=True,
        xaxis=dict(zeroline=True, zerolinewidth=2, range=[-5, 5]),
        yaxis=dict(zeroline=True, zerolinewidth=2, scaleanchor="x", range=[-5, 5])
    )
    
    return fig