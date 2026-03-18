"""
VADER Sentiment Analysis Visualizations
Creates comprehensive static plots for sentiment results
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Input files
VADER_CSV = "reddit_vader_results.csv"

# Output files
SENTIMENT_DIST_PNG = "sentiment_distribution.png"
COMPOUND_DIST_PNG = "compound_score_distribution.png"
SENTIMENT_SUBREDDIT_PNG = "sentiment_by_subreddit.png"
SENTIMENT_TEMPORAL_PNG = "sentiment_temporal_trend.png"
SENTIMENT_TYPE_PNG = "sentiment_by_type.png"
SENTIMENT_INTENSITY_PNG = "sentiment_intensity.png"
SENTIMENT_PATTERNS_PNG = "sentiment_ai_patterns.png"

# Set style
sns.set_style("whitegrid")
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 11


def plot_sentiment_distribution(df):
    """Plot overall sentiment distribution"""
    print("\nCreating sentiment distribution plot...")
    
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 6))
    
    # Sentiment label counts
    sentiment_counts = df['sentiment_label'].value_counts()
    sentiment_pcts = (sentiment_counts / len(df) * 100).round(1)
    
    colors = {'Positive': '#2ecc71', 'Negative': '#e74c3c', 'Neutral': '#95a5a6'}
    
    # Bar plot
    bars = ax1.bar(sentiment_counts.index, sentiment_counts.values, 
                   color=[colors[x] for x in sentiment_counts.index], alpha=0.8, edgecolor='black')
    ax1.set_ylabel('Number of Documents', fontsize=12, fontweight='bold')
    ax1.set_title('Sentiment Distribution (Counts)', fontsize=14, fontweight='bold')
    ax1.set_ylim(0, max(sentiment_counts.values) * 1.15)
    
    # Add percentage labels
    for bar, pct in zip(bars, sentiment_pcts):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{pct}%\n({int(height):,})',
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # Pie chart
    ax2.pie(sentiment_counts.values, labels=sentiment_counts.index,
            autopct='%1.1f%%', colors=[colors[x] for x in sentiment_counts.index],
            startangle=90, textprops={'fontsize': 11, 'fontweight': 'bold'})
    ax2.set_title('Sentiment Distribution (Percentage)', fontsize=14, fontweight='bold')
    
    # Compound score statistics
    mean_compound = df['compound'].mean()
    median_compound = df['compound'].median()
    
    ax3.text(0.5, 0.7, 'Compound Score Statistics', ha='center', fontsize=14, fontweight='bold')
    ax3.text(0.5, 0.5, f'Mean: {mean_compound:.4f}', ha='center', fontsize=12)
    ax3.text(0.5, 0.4, f'Median: {median_compound:.4f}', ha='center', fontsize=12)
    ax3.text(0.5, 0.3, f'Std Dev: {df["compound"].std():.4f}', ha='center', fontsize=12)
    ax3.text(0.5, 0.2, f'Min: {df["compound"].min():.4f}', ha='center', fontsize=12)
    ax3.text(0.5, 0.1, f'Max: {df["compound"].max():.4f}', ha='center', fontsize=12)
    ax3.axis('off')
    
    plt.tight_layout()
    plt.savefig(SENTIMENT_DIST_PNG, dpi=300, bbox_inches='tight')
    print(f"✅ Sentiment distribution saved to: {SENTIMENT_DIST_PNG}")
    plt.close()


def plot_compound_distribution(df):
    """Plot compound score distribution"""
    print("\nCreating compound score distribution plot...")
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Histogram
    ax1.hist(df['compound'], bins=50, color='#3498db', alpha=0.7, edgecolor='black')
    ax1.axvline(df['compound'].mean(), color='#e74c3c', linestyle='--', linewidth=2, label=f'Mean: {df["compound"].mean():.3f}')
    ax1.axvline(df['compound'].median(), color='#2ecc71', linestyle='--', linewidth=2, label=f'Median: {df["compound"].median():.3f}')
    ax1.axvline(0, color='black', linestyle='-', linewidth=1.5, alpha=0.5, label='Neutral (0)')
    ax1.set_xlabel('Compound Score', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Frequency', fontsize=12, fontweight='bold')
    ax1.set_title('Compound Score Distribution', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # Box plot by sentiment label
    sentiment_order = ['Negative', 'Neutral', 'Positive']
    colors_box = ['#e74c3c', '#95a5a6', '#2ecc71']
    
    bp = ax2.boxplot([df[df['sentiment_label']==s]['compound'].values for s in sentiment_order],
                     labels=sentiment_order, patch_artist=True, widths=0.6)
    
    for patch, color in zip(bp['boxes'], colors_box):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    ax2.axhline(0, color='black', linestyle='--', linewidth=1.5, alpha=0.5, label='Neutral (0)')
    ax2.set_ylabel('Compound Score', fontsize=12, fontweight='bold')
    ax2.set_title('Compound Score by Sentiment Label', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='y')
    ax2.legend(fontsize=10)
    
    plt.tight_layout()
    plt.savefig(COMPOUND_DIST_PNG, dpi=300, bbox_inches='tight')
    print(f"✅ Compound distribution saved to: {COMPOUND_DIST_PNG}")
    plt.close()


def plot_sentiment_by_subreddit(df):
    """Plot sentiment distribution by subreddit"""
    print("\nCreating sentiment by subreddit plot...")
    
    if 'subreddit' not in df.columns:
        print("⚠️  No subreddit column found, skipping...")
        return
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 12))
    
    # Stacked bar chart
    sentiment_sub = pd.crosstab(df['subreddit'], df['sentiment_label'], normalize='index') * 100
    sentiment_order = ['Positive', 'Neutral', 'Negative']
    colors = {'Positive': '#2ecc71', 'Neutral': '#95a5a6', 'Negative': '#e74c3c'}
    
    # Sort by average compound score
    sub_compound = df.groupby('subreddit')['compound'].mean().sort_values(ascending=False)
    sentiment_sub = sentiment_sub.loc[sub_compound.index]
    
    sentiment_sub[sentiment_order].plot(kind='barh', stacked=True, ax=ax1,
                                        color=[colors[x] for x in sentiment_order],
                                        alpha=0.85, edgecolor='black', linewidth=0.5)
    
    ax1.set_xlabel('Percentage of Documents (%)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Subreddit', fontsize=12, fontweight='bold')
    ax1.set_title('Sentiment Distribution by Subreddit', fontsize=14, fontweight='bold')
    ax1.legend(title='Sentiment', bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=10)
    ax1.set_xlim(0, 100)
    
    # Average compound score by subreddit
    sub_compound_df = df.groupby('subreddit')['compound'].agg(['mean', 'std']).sort_values('mean', ascending=True)
    
    bars = ax2.barh(range(len(sub_compound_df)), sub_compound_df['mean'], 
                    xerr=sub_compound_df['std'], color='#3498db', alpha=0.7, edgecolor='black')
    ax2.axvline(0, color='black', linestyle='--', linewidth=1.5, alpha=0.5)
    ax2.set_yticks(range(len(sub_compound_df)))
    ax2.set_yticklabels(sub_compound_df.index)
    ax2.set_xlabel('Average Compound Score', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Subreddit', fontsize=12, fontweight='bold')
    ax2.set_title('Average Sentiment by Subreddit (with std dev)', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='x')
    
    # Add value labels
    for i, (idx, row) in enumerate(sub_compound_df.iterrows()):
        ax2.text(row['mean'], i, f' {row["mean"]:.3f}', va='center', fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(SENTIMENT_SUBREDDIT_PNG, dpi=300, bbox_inches='tight')
    print(f"✅ Sentiment by subreddit saved to: {SENTIMENT_SUBREDDIT_PNG}")
    plt.close()


def plot_temporal_trend(df):
    """Plot sentiment trend over time"""
    print("\nCreating temporal sentiment trend plot...")
    
    if 'date_created' not in df.columns:
        print("⚠️  No date column found, skipping...")
        return
    
    try:
        df['month'] = pd.to_datetime(df['date_created'], errors='coerce').dt.to_period('M')
        df_temp = df.dropna(subset=['month'])
        
        if len(df_temp) == 0:
            print("⚠️  No valid dates found, skipping...")
            return
        
        # Monthly sentiment statistics
        monthly_stats = df_temp.groupby('month').agg({
            'compound': ['mean', 'std', 'count']
        }).reset_index()
        monthly_stats.columns = ['month', 'mean', 'std', 'count']
        monthly_stats['month'] = monthly_stats['month'].dt.to_timestamp()
        
        # Monthly sentiment distribution
        monthly_sent = df_temp.groupby(['month', 'sentiment_label']).size().unstack(fill_value=0)
        monthly_sent_pct = monthly_sent.div(monthly_sent.sum(axis=1), axis=0) * 100
        monthly_sent_pct.index = monthly_sent_pct.index.to_timestamp()
        
        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(14, 14))
        
        # Compound score over time
        ax1.plot(monthly_stats['month'], monthly_stats['mean'], marker='o', linewidth=2.5, 
                markersize=6, color='#3498db', label='Mean Compound Score')
        ax1.fill_between(monthly_stats['month'], 
                         monthly_stats['mean'] - monthly_stats['std'],
                         monthly_stats['mean'] + monthly_stats['std'],
                         alpha=0.3, color='#3498db', label='±1 Std Dev')
        ax1.axhline(0, color='black', linestyle='--', linewidth=1.5, alpha=0.5)
        ax1.set_ylabel('Compound Score', fontsize=12, fontweight='bold')
        ax1.set_title('Sentiment Trend Over Time (Compound Score)', fontsize=14, fontweight='bold')
        ax1.legend(fontsize=10)
        ax1.grid(True, alpha=0.3)
        
        # Sentiment distribution over time (area chart)
        colors = {'Positive': '#2ecc71', 'Neutral': '#95a5a6', 'Negative': '#e74c3c'}
        monthly_sent_pct[['Positive', 'Neutral', 'Negative']].plot.area(ax=ax2, 
                                                                         color=[colors[x] for x in ['Positive', 'Neutral', 'Negative']],
                                                                         alpha=0.7)
        ax2.set_ylabel('Percentage (%)', fontsize=12, fontweight='bold')
        ax2.set_title('Sentiment Distribution Over Time (Stacked Area)', fontsize=14, fontweight='bold')
        ax2.set_ylim(0, 100)
        ax2.legend(title='Sentiment', fontsize=10, title_fontsize=11)
        ax2.grid(True, alpha=0.3)
        
        # Document volume over time
        ax3.bar(monthly_stats['month'], monthly_stats['count'], color='#34495e', alpha=0.7, edgecolor='black')
        ax3.set_xlabel('Month', fontsize=12, fontweight='bold')
        ax3.set_ylabel('Number of Documents', fontsize=12, fontweight='bold')
        ax3.set_title('Document Volume Over Time', fontsize=14, fontweight='bold')
        ax3.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig(SENTIMENT_TEMPORAL_PNG, dpi=300, bbox_inches='tight')
        print(f"✅ Temporal trend saved to: {SENTIMENT_TEMPORAL_PNG}")
        plt.close()
    
    except Exception as e:
        print(f"⚠️  Error creating temporal plot: {e}")


def plot_sentiment_by_type(df):
    """Plot sentiment by post type (post vs comment)"""
    print("\nCreating sentiment by type plot...")
    
    if 'type' not in df.columns:
        print("⚠️  No type column found, skipping...")
        return
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Sentiment distribution
    type_sent = pd.crosstab(df['type'], df['sentiment_label'], normalize='index') * 100
    sentiment_order = ['Positive', 'Neutral', 'Negative']
    colors = {'Positive': '#2ecc71', 'Neutral': '#95a5a6', 'Negative': '#e74c3c'}
    
    type_sent[sentiment_order].plot(kind='bar', ax=ax1,
                                    color=[colors[x] for x in sentiment_order],
                                    alpha=0.8, edgecolor='black', width=0.7)
    ax1.set_ylabel('Percentage (%)', fontsize=12, fontweight='bold')
    ax1.set_xlabel('Content Type', fontsize=12, fontweight='bold')
    ax1.set_title('Sentiment Distribution by Type', fontsize=14, fontweight='bold')
    ax1.legend(title='Sentiment', fontsize=10, title_fontsize=11)
    ax1.set_xticklabels(ax1.get_xticklabels(), rotation=0)
    ax1.set_ylim(0, 100)
    
    # Compound score comparison
    type_compound = df.groupby('type')['compound'].agg(['mean', 'std']).reset_index()
    
    bars = ax2.bar(type_compound['type'], type_compound['mean'], yerr=type_compound['std'],
                   color=['#3498db', '#e74c3c'], alpha=0.7, edgecolor='black', width=0.6, capsize=10)
    ax2.axhline(0, color='black', linestyle='--', linewidth=1.5, alpha=0.5)
    ax2.set_ylabel('Compound Score', fontsize=12, fontweight='bold')
    ax2.set_xlabel('Content Type', fontsize=12, fontweight='bold')
    ax2.set_title('Average Sentiment by Type (with std dev)', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for bar, mean in zip(bars, type_compound['mean']):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 0.02 if height > 0 else height - 0.05,
                f'{mean:.4f}', ha='center', va='bottom' if height > 0 else 'top', 
                fontsize=11, fontweight='bold')
    
    # Perform t-test
    posts = df[df['type'] == 'post']['compound']
    comments = df[df['type'] == 'comment']['compound']
    t_stat, p_val = stats.ttest_ind(posts, comments)
    
    ax2.text(0.5, 0.95, f't-test: t={t_stat:.3f}, p={p_val:.4f}',
            transform=ax2.transAxes, ha='center', va='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5), fontsize=10)
    
    plt.tight_layout()
    plt.savefig(SENTIMENT_TYPE_PNG, dpi=300, bbox_inches='tight')
    print(f"✅ Sentiment by type saved to: {SENTIMENT_TYPE_PNG}")
    plt.close()


def plot_sentiment_intensity(df):
    """Plot sentiment intensity bands"""
    print("\nCreating sentiment intensity plot...")
    
    # Create intensity bands
    bins = [-1.01, -0.5, -0.05, 0.05, 0.5, 1.01]
    labels = ['Strongly\nNegative', 'Moderately\nNegative', 'Neutral', 
              'Moderately\nPositive', 'Strongly\nPositive']
    df['intensity_band'] = pd.cut(df['compound'], bins=bins, labels=labels)
    
    intensity_counts = df['intensity_band'].value_counts().reindex(labels)
    intensity_pcts = (intensity_counts / len(df) * 100).round(1)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Bar chart
    colors_intensity = ['#c0392b', '#e74c3c', '#95a5a6', '#2ecc71', '#27ae60']
    bars = ax1.bar(range(len(intensity_counts)), intensity_counts.values, 
                   color=colors_intensity, alpha=0.8, edgecolor='black')
    ax1.set_xticks(range(len(labels)))
    ax1.set_xticklabels(labels, fontsize=10)
    ax1.set_ylabel('Number of Documents', fontsize=12, fontweight='bold')
    ax1.set_title('Sentiment Intensity Distribution', fontsize=14, fontweight='bold')
    
    # Add percentage labels
    for bar, pct in zip(bars, intensity_pcts):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{pct}%\n({int(height):,})',
                ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    # Donut chart
    explode = (0.05, 0.05, 0, 0.05, 0.05)
    wedges, texts, autotexts = ax2.pie(intensity_counts.values, labels=labels,
                                        autopct='%1.1f%%', colors=colors_intensity,
                                        startangle=90, explode=explode,
                                        textprops={'fontsize': 10, 'fontweight': 'bold'})
    
    # Create donut
    centre_circle = plt.Circle((0,0), 0.70, fc='white')
    ax2.add_artist(centre_circle)
    ax2.set_title('Sentiment Intensity (Percentage)', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(SENTIMENT_INTENSITY_PNG, dpi=300, bbox_inches='tight')
    print(f"✅ Sentiment intensity saved to: {SENTIMENT_INTENSITY_PNG}")
    plt.close()


def plot_ai_pattern_sentiment(df):
    """Plot sentiment for AI-specific discussion patterns"""
    print("\nCreating AI pattern sentiment plot...")
    
    # Define patterns
    patterns = {
        'AI Models\n(ChatGPT, Copilot, etc.)': r'\b(chatgpt|copilot|claude|gpt|bard|gemini)\b',
        'Job Concerns\n(Replace, Layoff)': r'\b(replace|replac|layoff|obsolete|unemploy)\b',
        'Positive Actions\n(Opportunity, Help)': r'\b(opportunity|enhance|augment|assist|help|product)\b',
        'Skills\n(Learn, Creative)': r'\b(skill|creative|adapt|learn)\b',
        'Automation': r'\b(automat|autonomous|agent)\b',
    }
    
    pattern_stats = []
    
    for pattern_name, pattern_regex in patterns.items():
        df[f'mentions_{pattern_name}'] = df['vader_text'].str.contains(pattern_regex, case=False, na=False)
        
        if df[f'mentions_{pattern_name}'].any():
            subset = df[df[f'mentions_{pattern_name}']]
            pattern_stats.append({
                'pattern': pattern_name,
                'mean': subset['compound'].mean(),
                'std': subset['compound'].std(),
                'count': len(subset),
                'pos_pct': (subset['sentiment_label'] == 'Positive').sum() / len(subset) * 100,
                'neg_pct': (subset['sentiment_label'] == 'Negative').sum() / len(subset) * 100
            })
    
    pattern_df = pd.DataFrame(pattern_stats).sort_values('mean', ascending=True)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Compound scores
    bars = ax1.barh(range(len(pattern_df)), pattern_df['mean'], 
                    xerr=pattern_df['std'], color='#3498db', alpha=0.7, 
                    edgecolor='black', capsize=5)
    ax1.axvline(0, color='black', linestyle='--', linewidth=1.5, alpha=0.5)
    ax1.set_yticks(range(len(pattern_df)))
    ax1.set_yticklabels(pattern_df['pattern'])
    ax1.set_xlabel('Average Compound Score', fontsize=12, fontweight='bold')
    ax1.set_title('Sentiment by AI Discussion Pattern', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3, axis='x')
    
    # Add value labels and counts
    for i, (idx, row) in enumerate(pattern_df.iterrows()):
        ax1.text(row['mean'], i, f" {row['mean']:.3f} (n={row['count']})", 
                va='center', fontsize=9, fontweight='bold')
    
    # Stacked percentage
    pattern_df_sorted = pattern_df.set_index('pattern')
    x = np.arange(len(pattern_df_sorted))
    width = 0.6
    
    ax2.barh(x, pattern_df_sorted['pos_pct'], width, label='Positive', 
            color='#2ecc71', alpha=0.8, edgecolor='black')
    ax2.barh(x, pattern_df_sorted['neg_pct'], width, left=pattern_df_sorted['pos_pct'],
            label='Negative', color='#e74c3c', alpha=0.8, edgecolor='black')
    
    ax2.set_yticks(x)
    ax2.set_yticklabels(pattern_df_sorted.index)
    ax2.set_xlabel('Percentage (%)', fontsize=12, fontweight='bold')
    ax2.set_title('Positive/Negative Distribution by Pattern', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.set_xlim(0, 100)
    
    # Add percentage labels
    for i, (idx, row) in enumerate(pattern_df_sorted.iterrows()):
        ax2.text(row['pos_pct']/2, i, f"{row['pos_pct']:.1f}%", 
                ha='center', va='center', fontsize=9, fontweight='bold', color='white')
        ax2.text(row['pos_pct'] + row['neg_pct']/2, i, f"{row['neg_pct']:.1f}%",
                ha='center', va='center', fontsize=9, fontweight='bold', color='white')
    
    plt.tight_layout()
    plt.savefig(SENTIMENT_PATTERNS_PNG, dpi=300, bbox_inches='tight')
    print(f"✅ AI pattern sentiment saved to: {SENTIMENT_PATTERNS_PNG}")
    plt.close()


def main():
    print("=" * 70)
    print("VADER SENTIMENT ANALYSIS VISUALIZATIONS")
    print("=" * 70)
    
    # Load VADER results
    print("\nLoading VADER results...")
    df = pd.read_csv(VADER_CSV)
    print(f"  Loaded {len(df)} documents with sentiment scores")
    
    # Create all visualizations
    plot_sentiment_distribution(df)
    plot_compound_distribution(df)
    plot_sentiment_by_subreddit(df)
    plot_temporal_trend(df)
    plot_sentiment_by_type(df)
    plot_sentiment_intensity(df)
    plot_ai_pattern_sentiment(df)
    
    print("\n" + "=" * 70)
    print("✅ ALL VADER VISUALIZATIONS COMPLETE")
    print("=" * 70)
    print("\nGenerated files:")
    print(f"  📊 {SENTIMENT_DIST_PNG} - Overall sentiment distribution")
    print(f"  📊 {COMPOUND_DIST_PNG} - Compound score distribution")
    print(f"  📊 {SENTIMENT_SUBREDDIT_PNG} - Sentiment by subreddit")
    print(f"  📊 {SENTIMENT_TEMPORAL_PNG} - Sentiment over time")
    print(f"  📊 {SENTIMENT_TYPE_PNG} - Sentiment by post type")
    print(f"  📊 {SENTIMENT_INTENSITY_PNG} - Sentiment intensity bands")
    print(f"  📊 {SENTIMENT_PATTERNS_PNG} - AI pattern sentiment")
    print("\nUse these visualizations in your thesis!")


if __name__ == "__main__":
    main()