"""
Cross-Analysis Visualizations: Sentiment × Topics
Visualizes the relationship between VADER sentiment and LDA topics
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Input files
CROSS_CSV = "cross_analysis_results.csv"

# Output files
TOPIC_SENTIMENT_PNG = "topic_sentiment_comparison.png"
TOPIC_SENTIMENT_DIST_PNG = "topic_sentiment_distribution.png"
SUBREDDIT_HEATMAP_PNG = "subreddit_topic_sentiment_heatmap.png"
TEMPORAL_CROSS_PNG = "temporal_sentiment_by_topic.png"

# Topic labels
TOPIC_LABELS = {
    0: "AI Tool Integration",
    1: "Human Experience",
    2: "Job Displacement"
}

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 8)
plt.rcParams['font.size'] = 11


def plot_topic_sentiment_comparison(df):
    """Compare sentiment across topics"""
    print("\nCreating topic-sentiment comparison plot...")
    
    df_clean = df.dropna(subset=['dominant_topic'])
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
    
    # Box plot
    topic_order = sorted(df_clean['dominant_topic'].unique())
    topic_labels_list = [TOPIC_LABELS.get(int(t), f'Topic {int(t)}') for t in topic_order]
    
    data_for_box = [df_clean[df_clean['dominant_topic']==t]['compound'].values for t in topic_order]
    
    bp = ax1.boxplot(data_for_box, labels=topic_labels_list, patch_artist=True, widths=0.6)
    
    colors = ['#3498db', '#e74c3c', '#2ecc71']
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    ax1.axhline(0, color='black', linestyle='--', linewidth=1.5, alpha=0.5)
    ax1.set_ylabel('Compound Score', fontsize=12, fontweight='bold')
    ax1.set_title('Compound Score Distribution by Topic', fontsize=14, fontweight='bold')
    ax1.set_xticklabels(topic_labels_list, rotation=15, ha='right')
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Violin plot
    df_clean['topic_label'] = df_clean['dominant_topic'].map(
        lambda x: TOPIC_LABELS.get(int(x), f'Topic {int(x)}'))
    
    sns.violinplot(data=df_clean, x='topic_label', y='compound', ax=ax2, 
                   palette=colors, order=topic_labels_list, alpha=0.7)
    ax2.axhline(0, color='black', linestyle='--', linewidth=1.5, alpha=0.5)
    ax2.set_xlabel('Topic', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Compound Score', fontsize=12, fontweight='bold')
    ax2.set_title('Compound Score Density by Topic (Violin Plot)', fontsize=14, fontweight='bold')
    ax2.set_xticklabels(ax2.get_xticklabels(), rotation=15, ha='right')
    ax2.grid(True, alpha=0.3, axis='y')
    
    # Bar chart with error bars
    topic_stats = df_clean.groupby('dominant_topic')['compound'].agg(['mean', 'std', 'count']).reset_index()
    topic_stats['topic_label'] = topic_stats['dominant_topic'].map(
        lambda x: TOPIC_LABELS.get(int(x), f'Topic {int(x)}'))
    
    bars = ax3.bar(range(len(topic_stats)), topic_stats['mean'], 
                   yerr=topic_stats['std'], color=colors, alpha=0.7, 
                   edgecolor='black', capsize=10, width=0.6)
    ax3.axhline(0, color='black', linestyle='--', linewidth=1.5, alpha=0.5)
    ax3.set_xticks(range(len(topic_stats)))
    ax3.set_xticklabels(topic_stats['topic_label'], rotation=15, ha='right')
    ax3.set_ylabel('Mean Compound Score', fontsize=12, fontweight='bold')
    ax3.set_title('Average Sentiment by Topic (with std dev)', fontsize=14, fontweight='bold')
    ax3.grid(True, alpha=0.3, axis='y')
    
    # Add value labels and sample sizes
    for i, (bar, row) in enumerate(zip(bars, topic_stats.itertuples())):
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height + 0.03 if height > 0 else height - 0.05,
                f'{row.mean:.4f}\n(n={int(row.count):,})',
                ha='center', va='bottom' if height > 0 else 'top', 
                fontsize=10, fontweight='bold')
    
    # Statistical test results
    if len(topic_order) > 2:
        topic_groups = [df_clean[df_clean['dominant_topic']==t]['compound'].values for t in topic_order]
        f_stat, p_val = stats.f_oneway(*topic_groups)
        
        test_text = f'One-Way ANOVA\nF = {f_stat:.3f}, p = {p_val:.4f}\n'
        test_text += 'SIGNIFICANT' if p_val < 0.05 else 'NOT SIGNIFICANT'
        
        ax4.text(0.5, 0.6, test_text, ha='center', va='center',
                fontsize=14, fontweight='bold',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        # Add pairwise comparisons
        comparisons = []
        for i in range(len(topic_order)):
            for j in range(i+1, len(topic_order)):
                t_i, t_j = topic_order[i], topic_order[j]
                label_i = TOPIC_LABELS.get(int(t_i), f'T{int(t_i)}')
                label_j = TOPIC_LABELS.get(int(t_j), f'T{int(t_j)}')
                
                group_i = df_clean[df_clean['dominant_topic']==t_i]['compound']
                group_j = df_clean[df_clean['dominant_topic']==t_j]['compound']
                
                t_stat, p = stats.ttest_ind(group_i, group_j)
                sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'
                comparisons.append(f'{label_i} vs {label_j}: p={p:.4f} {sig}')
        
        comp_text = '\n'.join(comparisons)
        ax4.text(0.5, 0.3, comp_text, ha='center', va='top',
                fontsize=10, bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
    
    ax4.axis('off')
    ax4.set_title('Statistical Tests', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(TOPIC_SENTIMENT_PNG, dpi=300, bbox_inches='tight')
    print(f"✅ Topic-sentiment comparison saved to: {TOPIC_SENTIMENT_PNG}")
    plt.close()


def plot_topic_sentiment_distribution(df):
    """Plot sentiment label distribution for each topic"""
    print("\nCreating topic-sentiment distribution plot...")
    
    df_clean = df.dropna(subset=['dominant_topic'])
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Stacked bar chart
    topic_sentiment = pd.crosstab(df_clean['dominant_topic'], df_clean['sentiment_label'], normalize='index') * 100
    
    topic_labels_list = [TOPIC_LABELS.get(int(i), f'Topic {int(i)}') for i in topic_sentiment.index]
    topic_sentiment.index = topic_labels_list
    
    sentiment_order = ['Positive', 'Neutral', 'Negative']
    colors_sent = {'Positive': '#2ecc71', 'Neutral': '#95a5a6', 'Negative': '#e74c3c'}
    
    topic_sentiment[sentiment_order].plot(kind='barh', stacked=True, ax=ax1,
                                          color=[colors_sent[s] for s in sentiment_order],
                                          alpha=0.85, edgecolor='black', linewidth=0.5)
    
    ax1.set_xlabel('Percentage (%)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Topic', fontsize=12, fontweight='bold')
    ax1.set_title('Sentiment Distribution by Topic', fontsize=14, fontweight='bold')
    ax1.legend(title='Sentiment', fontsize=10, title_fontsize=11)
    ax1.set_xlim(0, 100)
    
    # Add percentage labels
    for container in ax1.containers:
        ax1.bar_label(container, fmt='%.0f%%', label_type='center', fontsize=9, fontweight='bold')
    
    # Grouped bar chart
    x = np.arange(len(topic_sentiment))
    width = 0.25
    
    for i, sent in enumerate(sentiment_order):
        offset = width * (i - 1)
        bars = ax2.bar(x + offset, topic_sentiment[sent], width, 
                      label=sent, color=colors_sent[sent], alpha=0.8, edgecolor='black')
        
        # Add value labels
        for bar in bars:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + 1,
                    f'{height:.0f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    ax2.set_ylabel('Percentage (%)', fontsize=12, fontweight='bold')
    ax2.set_xlabel('Topic', fontsize=12, fontweight='bold')
    ax2.set_title('Sentiment Distribution by Topic (Grouped)', fontsize=14, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(topic_labels_list, rotation=15, ha='right')
    ax2.legend(title='Sentiment', fontsize=10, title_fontsize=11)
    ax2.set_ylim(0, max(topic_sentiment.max()) + 10)
    ax2.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(TOPIC_SENTIMENT_DIST_PNG, dpi=300, bbox_inches='tight')
    print(f"✅ Topic-sentiment distribution saved to: {TOPIC_SENTIMENT_DIST_PNG}")
    plt.close()


def plot_subreddit_heatmap(df):
    """Create heatmap of subreddit × topic with sentiment color"""
    print("\nCreating subreddit-topic-sentiment heatmap...")
    
    if 'subreddit' not in df.columns:
        print("⚠️  No subreddit column found, skipping...")
        return
    
    df_clean = df.dropna(subset=['dominant_topic'])
    
    # Calculate average sentiment for each subreddit-topic combination
    heatmap_data = df_clean.groupby(['subreddit', 'dominant_topic'])['compound'].mean().unstack()
    heatmap_data.columns = [TOPIC_LABELS.get(int(c), f'Topic {int(c)}') for c in heatmap_data.columns]
    
    # Sort by overall sentiment
    heatmap_data['_mean'] = heatmap_data.mean(axis=1)
    heatmap_data = heatmap_data.sort_values('_mean', ascending=False).drop('_mean', axis=1)
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    sns.heatmap(heatmap_data, annot=True, fmt='.3f', cmap='RdYlGn', center=0,
                cbar_kws={'label': 'Average Compound Score'}, ax=ax,
                linewidths=0.5, linecolor='black', vmin=-0.5, vmax=0.5)
    
    ax.set_ylabel('Subreddit', fontsize=12, fontweight='bold')
    ax.set_xlabel('Topic', fontsize=12, fontweight='bold')
    ax.set_title('Average Sentiment by Subreddit and Topic\n(Heatmap)', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(SUBREDDIT_HEATMAP_PNG, dpi=300, bbox_inches='tight')
    print(f"✅ Subreddit heatmap saved to: {SUBREDDIT_HEATMAP_PNG}")
    plt.close()


def plot_temporal_cross(df):
    """Plot sentiment by topic over time"""
    print("\nCreating temporal sentiment-by-topic plot...")
    
    if 'date_created' not in df.columns:
        print("⚠️  No date column found, skipping...")
        return
    
    try:
        df['month'] = pd.to_datetime(df['date_created'], errors='coerce').dt.to_period('M')
        df_temp = df.dropna(subset=['month', 'dominant_topic'])
        
        if len(df_temp) == 0:
            print("⚠️  No valid dates found, skipping...")
            return
        
        # Monthly sentiment by topic
        monthly_topic_sent = df_temp.groupby(['month', 'dominant_topic'])['compound'].mean().unstack()
        monthly_topic_sent.columns = [TOPIC_LABELS.get(int(c), f'Topic {int(c)}') for c in monthly_topic_sent.columns]
        monthly_topic_sent.index = monthly_topic_sent.index.to_timestamp()
        
        fig, ax = plt.subplots(figsize=(14, 7))
        
        colors = ['#3498db', '#e74c3c', '#2ecc71']
        
        for i, col in enumerate(monthly_topic_sent.columns):
            ax.plot(monthly_topic_sent.index, monthly_topic_sent[col], 
                   marker='o', linewidth=2.5, markersize=6, 
                   color=colors[i], alpha=0.8, label=col)
        
        ax.axhline(0, color='black', linestyle='--', linewidth=1.5, alpha=0.5)
        ax.set_xlabel('Month', fontsize=12, fontweight='bold')
        ax.set_ylabel('Average Compound Score', fontsize=12, fontweight='bold')
        ax.set_title('Sentiment Evolution by Topic Over Time', fontsize=14, fontweight='bold')
        ax.legend(title='Topic', fontsize=10, title_fontsize=11)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(TEMPORAL_CROSS_PNG, dpi=300, bbox_inches='tight')
        print(f"✅ Temporal cross-analysis saved to: {TEMPORAL_CROSS_PNG}")
        plt.close()
    
    except Exception as e:
        print(f"⚠️  Error creating temporal plot: {e}")


def main():
    print("=" * 70)
    print("CROSS-ANALYSIS VISUALIZATIONS")
    print("=" * 70)
    
    # Load cross-analysis results
    print("\nLoading cross-analysis results...")
    df = pd.read_csv(CROSS_CSV)
    print(f"  Loaded {len(df)} documents with sentiment and topics")
    
    # Create visualizations
    plot_topic_sentiment_comparison(df)
    plot_topic_sentiment_distribution(df)
    plot_subreddit_heatmap(df)
    plot_temporal_cross(df)
    
    print("\n" + "=" * 70)
    print("✅ ALL CROSS-ANALYSIS VISUALIZATIONS COMPLETE")
    print("=" * 70)
    print("\nGenerated files:")
    print(f"  📊 {TOPIC_SENTIMENT_PNG} - Topic-sentiment comparison")
    print(f"  📊 {TOPIC_SENTIMENT_DIST_PNG} - Sentiment distribution by topic")
    print(f"  📊 {SUBREDDIT_HEATMAP_PNG} - Subreddit × topic heatmap")
    print(f"  📊 {TEMPORAL_CROSS_PNG} - Temporal sentiment by topic")
    print("\nUse these visualizations for RQ3 in your thesis!")


if __name__ == "__main__":
    main()