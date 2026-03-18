"""
LDA Topic Modeling Visualizations
Creates interactive pyLDAvis visualization and static plots
"""

import pandas as pd
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from gensim import corpora
from gensim.models import LdaModel
import pyLDAvis
import pyLDAvis.gensim_models as gensimvis

# Input files
INPUT_CSV = "reddit_preprocessed_lda_balanced.csv"
LDA_ANALYSIS = "reddit_lda_with_topics.csv"
COHERENCE_CSV = "lda_coherence_scores.csv"

# Output files
PYLDAVIS_HTML = "lda_visualization_interactive.html"
TOPIC_DIST_PNG = "topic_distribution.png"
TOPIC_SUBREDDIT_PNG = "topic_by_subreddit.png"
TOPIC_TEMPORAL_PNG = "topic_temporal_evolution.png"
COHERENCE_PNG = "coherence_scores.png"
TOPIC_WORDS_PNG = "topic_wordclouds.png"

# Topic labels
TOPIC_LABELS = {
    0: "AI Tool Integration",
    1: "Human Experience",
    2: "Job Displacement"
}

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 11


def load_lda_model(input_csv, num_topics=3):
    """Reload LDA model for visualization"""
    print("Loading data and rebuilding LDA model...")
    df = pd.read_csv(input_csv)
    tokens = df["lda_tokens"].apply(json.loads).tolist()
    
    dictionary = corpora.Dictionary(tokens)
    dictionary.filter_extremes(no_below=5, no_above=0.5)
    corpus = [dictionary.doc2bow(text) for text in tokens]
    
    print(f"Training LDA model with {num_topics} topics...")
    lda_model = LdaModel(
        corpus=corpus,
        id2word=dictionary,
        num_topics=num_topics,
        random_state=42,
        passes=15,
        alpha='auto',
        eta='auto'
    )
    
    return lda_model, corpus, dictionary


def create_pyldavis(lda_model, corpus, dictionary):
    """Create interactive pyLDAvis visualization"""
    print("\nCreating interactive pyLDAvis visualization...")
    
    # Prepare visualization
    vis_data = gensimvis.prepare(lda_model, corpus, dictionary, sort_topics=False)
    
    # Save to HTML
    pyLDAvis.save_html(vis_data, PYLDAVIS_HTML)
    print(f"✅ Interactive visualization saved to: {PYLDAVIS_HTML}")
    print(f"   Open this file in a web browser to explore topics interactively")


def plot_topic_distribution(df):
    """Plot overall topic distribution"""
    print("\nCreating topic distribution plot...")
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Count plot
    topic_counts = df['dominant_topic'].value_counts().sort_index()
    topic_pcts = (topic_counts / len(df) * 100).round(1)
    
    colors = ['#3498db', '#e74c3c', '#2ecc71']
    
    # Bar plot
    bars = ax1.bar(range(len(topic_counts)), topic_counts.values, color=colors, alpha=0.8, edgecolor='black')
    ax1.set_xlabel('Topic', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Number of Documents', fontsize=12, fontweight='bold')
    ax1.set_title('Document Distribution Across Topics', fontsize=14, fontweight='bold')
    ax1.set_xticks(range(len(topic_counts)))
    ax1.set_xticklabels([TOPIC_LABELS.get(i, f'Topic {i}') for i in topic_counts.index], rotation=15, ha='right')
    
    # Add percentage labels on bars
    for i, (bar, pct) in enumerate(zip(bars, topic_pcts)):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{pct}%\n({int(height):,})',
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # Pie chart
    ax2.pie(topic_counts.values, labels=[TOPIC_LABELS.get(i, f'Topic {i}') for i in topic_counts.index],
            autopct='%1.1f%%', colors=colors, startangle=90, textprops={'fontsize': 11, 'fontweight': 'bold'})
    ax2.set_title('Topic Distribution (Percentage)', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(TOPIC_DIST_PNG, dpi=300, bbox_inches='tight')
    print(f"✅ Topic distribution saved to: {TOPIC_DIST_PNG}")
    plt.close()


def plot_topic_by_subreddit(df):
    """Plot topic distribution by subreddit"""
    print("\nCreating topic by subreddit plot...")
    
    if 'subreddit' not in df.columns:
        print("⚠️  No subreddit column found, skipping...")
        return
    
    # Create cross-tabulation
    topic_sub = pd.crosstab(df['subreddit'], df['dominant_topic'], normalize='index') * 100
    topic_sub = topic_sub.sort_values(by=0, ascending=False)
    
    # Rename columns with topic labels
    topic_sub.columns = [TOPIC_LABELS.get(i, f'Topic {i}') for i in topic_sub.columns]
    
    fig, ax = plt.subplots(figsize=(14, 8))
    
    topic_sub.plot(kind='barh', stacked=True, ax=ax, 
                   color=['#3498db', '#e74c3c', '#2ecc71'], alpha=0.85, edgecolor='black', linewidth=0.5)
    
    ax.set_xlabel('Percentage of Documents (%)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Subreddit', fontsize=12, fontweight='bold')
    ax.set_title('Topic Distribution by Subreddit', fontsize=14, fontweight='bold')
    ax.legend(title='Topic', bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=10)
    ax.set_xlim(0, 100)
    
    # Add percentage labels
    for container in ax.containers:
        ax.bar_label(container, fmt='%.0f%%', label_type='center', fontsize=8, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(TOPIC_SUBREDDIT_PNG, dpi=300, bbox_inches='tight')
    print(f"✅ Topic by subreddit saved to: {TOPIC_SUBREDDIT_PNG}")
    plt.close()


def plot_temporal_evolution(df):
    """Plot topic evolution over time"""
    print("\nCreating temporal evolution plot...")
    
    if 'date_created' not in df.columns:
        print("⚠️  No date column found, skipping...")
        return
    
    try:
        df['month'] = pd.to_datetime(df['date_created'], errors='coerce').dt.to_period('M')
        df_temp = df.dropna(subset=['month'])
        
        if len(df_temp) == 0:
            print("⚠️  No valid dates found, skipping...")
            return
        
        # Monthly topic counts
        monthly_topics = df_temp.groupby(['month', 'dominant_topic']).size().unstack(fill_value=0)
        monthly_topics.columns = [TOPIC_LABELS.get(i, f'Topic {i}') for i in monthly_topics.columns]
        
        # Convert period to timestamp for plotting
        monthly_topics.index = monthly_topics.index.to_timestamp()
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
        
        # Absolute counts
        monthly_topics.plot(ax=ax1, marker='o', linewidth=2.5, markersize=6,
                           color=['#3498db', '#e74c3c', '#2ecc71'], alpha=0.8)
        ax1.set_xlabel('Month', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Number of Documents', fontsize=12, fontweight='bold')
        ax1.set_title('Topic Evolution Over Time (Absolute Counts)', fontsize=14, fontweight='bold')
        ax1.legend(title='Topic', fontsize=10, title_fontsize=11)
        ax1.grid(True, alpha=0.3)
        
        # Percentage (normalized)
        monthly_pct = monthly_topics.div(monthly_topics.sum(axis=1), axis=0) * 100
        monthly_pct.plot(ax=ax2, marker='o', linewidth=2.5, markersize=6,
                        color=['#3498db', '#e74c3c', '#2ecc71'], alpha=0.8)
        ax2.set_xlabel('Month', fontsize=12, fontweight='bold')
        ax2.set_ylabel('Percentage of Documents (%)', fontsize=12, fontweight='bold')
        ax2.set_title('Topic Evolution Over Time (Percentage)', fontsize=14, fontweight='bold')
        ax2.legend(title='Topic', fontsize=10, title_fontsize=11)
        ax2.set_ylim(0, 100)
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(TOPIC_TEMPORAL_PNG, dpi=300, bbox_inches='tight')
        print(f"✅ Temporal evolution saved to: {TOPIC_TEMPORAL_PNG}")
        plt.close()
    
    except Exception as e:
        print(f"⚠️  Error creating temporal plot: {e}")


def plot_coherence_scores():
    """Plot coherence scores for different topic numbers"""
    print("\nCreating coherence scores plot...")
    
    try:
        coherence_df = pd.read_csv(COHERENCE_CSV)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        ax.plot(coherence_df['num_topics'], coherence_df['coherence'], 
                marker='o', linewidth=2.5, markersize=10, color='#3498db', alpha=0.8)
        
        # Highlight optimal
        optimal_idx = coherence_df['coherence'].idxmax()
        optimal_k = coherence_df.loc[optimal_idx, 'num_topics']
        optimal_score = coherence_df.loc[optimal_idx, 'coherence']
        
        ax.plot(optimal_k, optimal_score, marker='*', markersize=20, 
                color='#e74c3c', label=f'Optimal: {int(optimal_k)} topics (c_v={optimal_score:.4f})')
        
        ax.set_xlabel('Number of Topics', fontsize=12, fontweight='bold')
        ax.set_ylabel('Coherence Score (c_v)', fontsize=12, fontweight='bold')
        ax.set_title('LDA Model Coherence by Number of Topics', fontsize=14, fontweight='bold')
        ax.set_xticks(coherence_df['num_topics'])
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=11)
        
        # Add value labels
        for _, row in coherence_df.iterrows():
            ax.annotate(f'{row["coherence"]:.3f}', 
                       (row['num_topics'], row['coherence']),
                       textcoords="offset points", xytext=(0,10), ha='center', fontsize=9)
        
        plt.tight_layout()
        plt.savefig(COHERENCE_PNG, dpi=300, bbox_inches='tight')
        print(f"✅ Coherence scores saved to: {COHERENCE_PNG}")
        plt.close()
    
    except Exception as e:
        print(f"⚠️  Error creating coherence plot: {e}")


def plot_topic_wordclouds(lda_model):
    """Create word clouds for each topic"""
    print("\nCreating topic word clouds...")
    
    try:
        from wordcloud import WordCloud
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        for topic_id in range(lda_model.num_topics):
            # Get topic words and weights
            topic_words = dict(lda_model.show_topic(topic_id, topn=50))
            
            # Create word cloud
            wc = WordCloud(width=600, height=400, background_color='white',
                          colormap='viridis', relative_scaling=0.5,
                          min_font_size=10).generate_from_frequencies(topic_words)
            
            axes[topic_id].imshow(wc, interpolation='bilinear')
            axes[topic_id].axis('off')
            axes[topic_id].set_title(f'{TOPIC_LABELS.get(topic_id, f"Topic {topic_id}")}',
                                    fontsize=14, fontweight='bold', pad=10)
        
        plt.tight_layout()
        plt.savefig(TOPIC_WORDS_PNG, dpi=300, bbox_inches='tight')
        print(f"✅ Topic word clouds saved to: {TOPIC_WORDS_PNG}")
        plt.close()
    
    except ImportError:
        print("⚠️  WordCloud library not installed. Skipping word clouds.")
        print("   Install with: pip install wordcloud")
    except Exception as e:
        print(f"⚠️  Error creating word clouds: {e}")


def main():
    print("=" * 70)
    print("LDA TOPIC MODELING VISUALIZATIONS")
    print("=" * 70)
    
    # Load LDA results
    print("\nLoading LDA results...")
    df = pd.read_csv(LDA_ANALYSIS)
    print(f"  Loaded {len(df)} documents with topic assignments")
    
    # Create static plots
    plot_topic_distribution(df)
    plot_topic_by_subreddit(df)
    plot_temporal_evolution(df)
    plot_coherence_scores()
    
    # Rebuild model for pyLDAvis and word clouds
    num_topics = int(df['dominant_topic'].nunique())
    lda_model, corpus, dictionary = load_lda_model(INPUT_CSV, num_topics=num_topics)
    
    # Create interactive visualization
    create_pyldavis(lda_model, corpus, dictionary)
    
    # Create word clouds
    plot_topic_wordclouds(lda_model)
    
    print("\n" + "=" * 70)
    print("✅ ALL LDA VISUALIZATIONS COMPLETE")
    print("=" * 70)
    print("\nGenerated files:")
    print(f"  📊 {PYLDAVIS_HTML} - Interactive topic visualization (open in browser)")
    print(f"  📊 {TOPIC_DIST_PNG} - Topic distribution")
    print(f"  📊 {TOPIC_SUBREDDIT_PNG} - Topics by subreddit")
    print(f"  📊 {TOPIC_TEMPORAL_PNG} - Topic evolution over time")
    print(f"  📊 {COHERENCE_PNG} - Coherence scores")
    print(f"  📊 {TOPIC_WORDS_PNG} - Topic word clouds")
    print("\nUse these visualizations in your thesis!")


if __name__ == "__main__":
    main()