"""
Reusable visualization functions
"""
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, precision_recall_curve


def plot_time_series(df, x_col, y_col, title, color=None, group_by=None):
    """Create time series plot"""
    if group_by:
        fig = px.line(df, x=x_col, y=y_col, color=group_by, title=title)
    else:
        fig = px.line(df, x=x_col, y=y_col, title=title, color_discrete_sequence=[color] if color else None)
    
    fig.update_layout(
        xaxis_title=x_col,
        yaxis_title=y_col,
        hovermode='x unified'
    )
    return fig


def plot_distribution(df, column, title, bins=30):
    """Create distribution histogram"""
    fig = px.histogram(df, x=column, nbins=bins, title=title)
    fig.update_layout(
        xaxis_title=column,
        yaxis_title='Frequency'
    )
    return fig


def plot_bar_chart(df, x_col, y_col, title, color=None, orientation='v'):
    """Create bar chart - handles both single column and multiple columns for y_col"""
    # Check if y_col is a list (multiple columns)
    if isinstance(y_col, list):
        # Create a figure with multiple traces
        fig = go.Figure()
        
        for col in y_col:
            if col in df.columns:
                if orientation == 'v':
                    fig.add_trace(go.Bar(x=df[x_col], y=df[col], name=col))
                else:
                    fig.add_trace(go.Bar(x=df[col], y=df[x_col], name=col, orientation='h'))
        
        fig.update_layout(
            title=title,
            xaxis_title=x_col if orientation == 'v' else 'Value',
            yaxis_title='Value' if orientation == 'v' else x_col,
            barmode='group'
        )
    else:
        # Single column - use plotly express
        if orientation == 'v':
            fig = px.bar(df, x=x_col, y=y_col, title=title, color=color)
        else:
            fig = px.bar(df, x=y_col, y=x_col, title=title, color=color, orientation='h')
        
        fig.update_layout(
            xaxis_title=x_col if orientation == 'v' else y_col,
            yaxis_title=y_col if orientation == 'v' else x_col
        )
    
    return fig


def plot_pie_chart(df, names_col, values_col, title):
    """Create pie chart"""
    fig = px.pie(df, names=names_col, values=values_col, title=title)
    return fig


def plot_correlation_heatmap(df, title='Correlation Heatmap'):
    """Create correlation heatmap"""
    corr = df.corr()
    
    fig = go.Figure(data=go.Heatmap(
        z=corr.values,
        x=corr.columns,
        y=corr.columns,
        colorscale='RdBu',
        zmid=0,
        text=corr.values,
        texttemplate='%{text:.2f}',
        textfont={"size": 10},
        colorbar=dict(title="Correlation")
    ))
    
    fig.update_layout(
        title=title,
        width=800,
        height=600
    )
    
    return fig


def plot_confusion_matrix(y_true, y_pred, labels=None, title='Confusion Matrix'):
    """Create confusion matrix visualization"""
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    
    fig = go.Figure(data=go.Heatmap(
        z=cm,
        x=labels if labels else [f'Class {i}' for i in range(len(cm))],
        y=labels if labels else [f'Class {i}' for i in range(len(cm))],
        colorscale='Blues',
        text=cm,
        texttemplate='%{text}',
        textfont={"size": 14},
        colorbar=dict(title="Count")
    ))
    
    fig.update_layout(
        title=title,
        xaxis_title='Predicted',
        yaxis_title='Actual'
    )
    
    return fig


def plot_roc_curve(y_true, y_pred_proba, title='ROC Curve'):
    """Create ROC curve"""
    fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
    auc_score = np.trapz(tpr, fpr)
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=fpr,
        y=tpr,
        mode='lines',
        name=f'ROC Curve (AUC = {auc_score:.3f})',
        line=dict(width=2)
    ))
    
    fig.add_trace(go.Scatter(
        x=[0, 1],
        y=[0, 1],
        mode='lines',
        name='Random Classifier',
        line=dict(dash='dash', color='gray')
    ))
    
    fig.update_layout(
        title=title,
        xaxis_title='False Positive Rate',
        yaxis_title='True Positive Rate',
        width=600,
        height=500
    )
    
    return fig


def plot_precision_recall_curve(y_true, y_pred_proba, title='Precision-Recall Curve'):
    """Create Precision-Recall curve"""
    precision, recall, thresholds = precision_recall_curve(y_true, y_pred_proba)
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=recall,
        y=precision,
        mode='lines',
        name='Precision-Recall Curve',
        line=dict(width=2)
    ))
    
    fig.update_layout(
        title=title,
        xaxis_title='Recall',
        yaxis_title='Precision',
        width=600,
        height=500
    )
    
    return fig


def plot_feature_importance(importance_df, title='Feature Importance', top_n=20):
    """Create feature importance bar chart"""
    top_features = importance_df.head(top_n)
    
    fig = px.bar(
        top_features,
        x='importance',
        y='feature',
        orientation='h',
        title=title
    )
    
    fig.update_layout(
        xaxis_title='Importance',
        yaxis_title='Feature',
        height=max(400, len(top_features) * 30)
    )
    
    return fig


def plot_box_plot(df, x_col, y_col, title, color=None):
    """Create box plot"""
    fig = px.box(df, x=x_col, y=y_col, color=color, title=title)
    return fig


def plot_scatter(df, x_col, y_col, title, color=None, size=None):
    """Create scatter plot"""
    fig = px.scatter(df, x=x_col, y=y_col, color=color, size=size, title=title)
    return fig


def plot_multi_line(df, x_col, y_cols, title, labels=None):
    """Create multi-line plot"""
    fig = go.Figure()
    
    for i, col in enumerate(y_cols):
        label = labels[i] if labels and i < len(labels) else col
        fig.add_trace(go.Scatter(
            x=df[x_col],
            y=df[col],
            mode='lines+markers',
            name=label
        ))
    
    fig.update_layout(
        title=title,
        xaxis_title=x_col,
        yaxis_title='Value',
        hovermode='x unified'
    )
    
    return fig


def plot_gauge(value, min_val, max_val, title, threshold=None):
    """Create gauge chart"""
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': title},
        gauge={
            'axis': {'range': [min_val, max_val]},
            'bar': {'color': "darkblue"},
            'steps': [
                {'range': [min_val, threshold if threshold else max_val * 0.7], 'color': "lightgray"},
                {'range': [threshold if threshold else max_val * 0.7, max_val], 'color': "gray"}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': threshold if threshold else max_val * 0.8
            }
        }
    ))
    
    return fig


def plot_sunburst(df, path_cols, value_col, title):
    """Create sunburst chart"""
    fig = px.sunburst(df, path=path_cols, values=value_col, title=title)
    return fig


def plot_treemap(df, path_col, value_col, title):
    """Create treemap"""
    fig = px.treemap(df, path=[path_col], values=value_col, title=title)
    return fig


def plot_waterfall(categories, values, title='Waterfall Chart'):
    """Create waterfall chart"""
    fig = go.Figure(go.Waterfall(
        orientation="v",
        measure=["relative"] * (len(categories) - 1) + ["total"],
        x=categories,
        textposition="outside",
        text=[f"{v:+.1f}" for v in values],
        y=values,
        connector={"line": {"color": "rgb(63, 63, 63)"}},
    ))
    
    fig.update_layout(
        title=title,
        showlegend=False
    )
    
    return fig

