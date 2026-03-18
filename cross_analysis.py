"""
Cross-Analysis: VADER Sentiment + LDA Topics (Improved)
Combines sentiment and topic results to answer RQ3
Includes: validation, topic labels, effect sizes, pairwise comparisons
"""

import pandas as pd
import numpy as np
from scipy import stats

VADER_CSV = "reddit_vader_results.csv"
LDA_CSV = "reddit_lda_with_topics.csv"
OUTPUT_CSV = "cross_analysis_results.csv"
REPORT_TXT = "cross_analysis_report.txt"

# Topic labels for interpretation (update these based on your LDA results)
TOPIC_LABELS = {
    0: "AI Tool Integration & Technical Practice",
    1: "General Discussion & Human Experience",
    2: "Career Impact & Job Displacement"
}


def calculate_eta_squared(f_stat, df_between, df_within):
    """Calculate eta-squared effect size for ANOVA"""
    ss_between = f_stat * df_between
    ss_total = ss_between + df_within
    return ss_between / ss_total if ss_total > 0 else 0


def cohens_d(group1, group2):
    """Calculate Cohen's d effect size"""
    n1, n2 = len(group1), len(group2)
    var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
    pooled_std = np.sqrt(((n1-1)*var1 + (n2-1)*var2) / (n1+n2-2))
    return (np.mean(group1) - np.mean(group2)) / pooled_std


def interpret_effect_size(d):
    """Interpret Cohen's d"""
    abs_d = abs(d)
    if abs_d < 0.2:
        return "negligible"
    elif abs_d < 0.5:
        return "small"
    elif abs_d < 0.8:
        return "medium"
    else:
        return "large"


def main():
    print("=" * 70)
    print("ENHANCED CROSS-ANALYSIS: Sentiment × Topics")
    print("=" * 70)

    # Load datasets
    print("\nLoading datasets...")
    vader_df = pd.read_csv(VADER_CSV)
    lda_df = pd.read_csv(LDA_CSV)

    print(f"  VADER: {len(vader_df)} rows")
    print(f"  LDA: {len(lda_df)} rows")

    # Validation: Check row count match
    if len(vader_df) != len(lda_df):
        print(f"\n⚠️  WARNING: Row count mismatch!")
        print(f"  VADER has {len(vader_df)} rows, LDA has {len(lda_df)} rows")
        print(f"  Difference: {abs(len(vader_df) - len(lda_df))} rows")
        print(f"  This may indicate different filtering in preprocessing steps.")
        print(f"  Proceeding with index-based merge using first {min(len(vader_df), len(lda_df))} rows...")

        # Truncate to shorter length
        min_len = min(len(vader_df), len(lda_df))
        vader_df = vader_df.iloc[:min_len].reset_index(drop=True)
        lda_df = lda_df.iloc[:min_len].reset_index(drop=True)
        print(f"  ✅ Aligned to {min_len} rows")

    # Reset indices to ensure alignment
    vader_df = vader_df.reset_index(drop=True)
    lda_df = lda_df.reset_index(drop=True)

    # Merge datasets
    merged = vader_df.copy()
    merged['dominant_topic'] = lda_df['dominant_topic']
    merged['topic_keywords'] = lda_df['topic_keywords']
    merged['topic_confidence'] = lda_df['topic_confidence']

    print(f"  Merged: {len(merged)} rows")

    # Save merged dataset
    merged.to_csv(OUTPUT_CSV, index=False)
    print(f"\n✅ Merged dataset saved to: {OUTPUT_CSV}")

    # Initialize report
    report = []
    report.append("=" * 70)
    report.append("ENHANCED CROSS-ANALYSIS REPORT: Sentiment × Topics")
    report.append("=" * 70)
    report.append("")
    report.append("Topic Labels:")
    for topic_id, label in TOPIC_LABELS.items():
        report.append(f"  Topic {topic_id}: {label}")
    report.append("")

    # ================================================================
    # RQ3: SENTIMENT BY TOPIC
    # ================================================================
    print("\n" + "=" * 70)
    print("RQ3: PUBLIC PERCEPTIONS - Sentiment by Topic")
    print("=" * 70)

    report.append("=" * 70)
    report.append("RESEARCH QUESTION 3: Public Perceptions Analysis")
    report.append("=" * 70)
    report.append("")

    # Average sentiment per topic
    topic_sentiment = merged.groupby('dominant_topic')['compound'].agg([
        'mean', 'std', 'count', 'min', 'max'
    ]).round(4)

    print("\nSentiment Statistics by Topic:")
    for topic_id in topic_sentiment.index:
        label = TOPIC_LABELS.get(topic_id, f"Topic {topic_id}")
        print(f"\n{label} (Topic {topic_id}):")
        print(f"  Mean: {topic_sentiment.loc[topic_id, 'mean']:.4f}")
        print(f"  SD: {topic_sentiment.loc[topic_id, 'std']:.4f}")
        print(f"  N: {int(topic_sentiment.loc[topic_id, 'count'])}")

    report.append("Sentiment Statistics by Topic:")
    report.append(topic_sentiment.to_string())
    report.append("")

    # Sentiment distribution per topic
    print("\n" + "=" * 70)
    print("SENTIMENT DISTRIBUTION BY TOPIC")
    print("=" * 70)

    report.append("=" * 70)
    report.append("Sentiment Label Distribution by Topic (%)")
    report.append("=" * 70)
    report.append("")

    for topic_id in sorted(merged['dominant_topic'].dropna().unique()):
        topic_data = merged[merged['dominant_topic'] == topic_id]

        if len(topic_data) == 0:
            continue

        sentiment_dist = topic_data['sentiment_label'].value_counts(normalize=True).mul(100).round(2)

        # Get keywords safely
        keywords_series = topic_data['topic_keywords'].dropna()
        if len(keywords_series) > 0:
            keywords = str(keywords_series.iloc[0])[:60]
        else:
            keywords = "No keywords available"

        label = TOPIC_LABELS.get(topic_id, f"Topic {topic_id}")

        print(f"\n{label} (Topic {int(topic_id)}):")
        print(f"  Keywords: {keywords}...")
        print(f"  Positive: {sentiment_dist.get('Positive', 0):.1f}%")
        print(f"  Negative: {sentiment_dist.get('Negative', 0):.1f}%")
        print(f"  Neutral:  {sentiment_dist.get('Neutral', 0):.1f}%")
        print(f"  Avg Compound: {topic_data['compound'].mean():.4f}")

        report.append(f"\n{label} (Topic {int(topic_id)}):")
        report.append(f"  Keywords: {keywords}")
        report.append(f"  Positive: {sentiment_dist.get('Positive', 0):.1f}%")
        report.append(f"  Negative: {sentiment_dist.get('Negative', 0):.1f}%")
        report.append(f"  Neutral:  {sentiment_dist.get('Neutral', 0):.1f}%")
        report.append(f"  Mean compound: {topic_data['compound'].mean():.4f}")

    report.append("")

    # ================================================================
    # STATISTICAL COMPARISON WITH EFFECT SIZES
    # ================================================================
    print("\n" + "=" * 70)
    print("STATISTICAL COMPARISON ACROSS TOPICS")
    print("=" * 70)

    report.append("=" * 70)
    report.append("Statistical Tests")
    report.append("=" * 70)
    report.append("")

    # Filter out NaN topics
    merged_clean = merged.dropna(subset=['dominant_topic'])
    topic_groups = [group['compound'].values for name, group in merged_clean.groupby('dominant_topic')]

    if len(topic_groups) > 2:
        # ANOVA
        f_stat, p_value = stats.f_oneway(*topic_groups)

        # Calculate effect size (eta-squared)
        df_between = len(topic_groups) - 1
        df_within = len(merged_clean) - len(topic_groups)
        eta_squared = calculate_eta_squared(f_stat, df_between, df_within)

        print(f"\nOne-Way ANOVA (sentiment across topics):")
        print(f"  F-statistic: {f_stat:.4f}")
        print(f"  p-value: {p_value:.6f}")
        print(f"  η² (eta-squared): {eta_squared:.4f}")
        if eta_squared < 0.01:
            effect_interp = "negligible"
        elif eta_squared < 0.06:
            effect_interp = "small"
        elif eta_squared < 0.14:
            effect_interp = "medium"
        else:
            effect_interp = "large"
        print(f"  Effect size: {effect_interp}")
        print(f"  Result: {'SIGNIFICANT' if p_value < 0.05 else 'NOT SIGNIFICANT'} differences (α=0.05)")

        report.append("One-Way ANOVA (H0: equal sentiment across topics):")
        report.append(f"  F-statistic: {f_stat:.4f}")
        report.append(f"  p-value: {p_value:.6f}")
        report.append(f"  η² (eta-squared): {eta_squared:.4f} ({effect_interp} effect)")
        report.append(f"  Result: {'SIGNIFICANT' if p_value < 0.05 else 'NOT SIGNIFICANT'} (α=0.05)")
        report.append(f"  Interpretation: Topics {'DO' if p_value < 0.05 else 'DO NOT'} differ significantly in sentiment")
        report.append("")

    # Find most positive and negative topics
    topic_means = merged_clean.groupby('dominant_topic')['compound'].mean().sort_values()

    most_negative_topic = int(topic_means.idxmin())
    most_positive_topic = int(topic_means.idxmax())

    most_negative_label = TOPIC_LABELS.get(most_negative_topic, f"Topic {most_negative_topic}")
    most_positive_label = TOPIC_LABELS.get(most_positive_topic, f"Topic {most_positive_topic}")

    print(f"\nMost negative: {most_negative_label} (Topic {most_negative_topic}, avg: {topic_means[most_negative_topic]:.4f})")
    print(f"Most positive: {most_positive_label} (Topic {most_positive_topic}, avg: {topic_means[most_positive_topic]:.4f})")

    report.append(f"Most negative topic: {most_negative_label} (Topic {most_negative_topic}, mean = {topic_means[most_negative_topic]:.4f})")
    report.append(f"Most positive topic: {most_positive_label} (Topic {most_positive_topic}, mean = {topic_means[most_positive_topic]:.4f})")
    report.append("")

    # ================================================================
    # PAIRWISE COMPARISONS
    # ================================================================
    if len(topic_groups) == 3:
        print("\n" + "=" * 70)
        print("PAIRWISE TOPIC COMPARISONS (with effect sizes)")
        print("=" * 70)

        report.append("=" * 70)
        report.append("Pairwise Topic Comparisons")
        report.append("=" * 70)
        report.append("")

        topic_ids = sorted(merged_clean['dominant_topic'].unique())

        for i in range(len(topic_ids)):
            for j in range(i+1, len(topic_ids)):
                topic_i = int(topic_ids[i])
                topic_j = int(topic_ids[j])

                group_i = merged_clean[merged_clean['dominant_topic'] == topic_i]['compound']
                group_j = merged_clean[merged_clean['dominant_topic'] == topic_j]['compound']

                t_stat, p_val = stats.ttest_ind(group_i, group_j)
                d = cohens_d(group_i, group_j)

                label_i = TOPIC_LABELS.get(topic_i, f"Topic {topic_i}")
                label_j = TOPIC_LABELS.get(topic_j, f"Topic {topic_j}")

                print(f"\n{label_i} vs {label_j}:")
                print(f"  t = {t_stat:.4f}, p = {p_val:.6f}")
                print(f"  Cohen's d = {d:.4f} ({interpret_effect_size(d)} effect)")
                print(f"  Result: {'SIGNIFICANT' if p_val < 0.05 else 'NOT SIGNIFICANT'}")

                report.append(f"\n{label_i} (Topic {topic_i}) vs {label_j} (Topic {topic_j}):")
                report.append(f"  t-statistic: {t_stat:.4f}")
                report.append(f"  p-value: {p_val:.6f}")
                report.append(f"  Cohen's d: {d:.4f} ({interpret_effect_size(d)} effect)")
                report.append(f"  Result: {'SIGNIFICANT' if p_val < 0.05 else 'NOT SIGNIFICANT'} difference")

        report.append("")

    # ================================================================
    # SUBREDDIT × TOPIC × SENTIMENT
    # ================================================================
    if 'subreddit' in merged.columns:
        print("\n" + "=" * 70)
        print("SUBREDDIT × TOPIC × SENTIMENT")
        print("=" * 70)

        report.append("=" * 70)
        report.append("Subreddit Analysis (Topic × Sentiment)")
        report.append("=" * 70)
        report.append("")

        for subreddit in sorted(merged['subreddit'].unique()):
            sub_data = merged[merged['subreddit'] == subreddit]

            print(f"\nr/{subreddit}:")
            report.append(f"\nr/{subreddit}:")

            # Most common topics with labels
            top_topics = sub_data['dominant_topic'].value_counts().head(3)
            topic_list = [f"{TOPIC_LABELS.get(t, f'Topic {t}')} ({int(t)})" for t in top_topics.index.tolist()]
            print(f"  Top topics: {', '.join(topic_list)}")
            report.append(f"  Top topics: {', '.join(topic_list)}")

            # Average sentiment
            avg_compound = sub_data['compound'].mean()
            print(f"  Avg sentiment: {avg_compound:.4f}")
            report.append(f"  Avg sentiment: {avg_compound:.4f}")

            # Sentiment distribution
            sentiment_dist = sub_data['sentiment_label'].value_counts(normalize=True).mul(100).round(1)
            print(f"  Sentiment: Pos {sentiment_dist.get('Positive', 0):.1f}%, Neg {sentiment_dist.get('Negative', 0):.1f}%, Neu {sentiment_dist.get('Neutral', 0):.1f}%")
            report.append(f"  Sentiment: Pos {sentiment_dist.get('Positive', 0):.1f}%, Neg {sentiment_dist.get('Negative', 0):.1f}%, Neu {sentiment_dist.get('Neutral', 0):.1f}%")

        report.append("")

    # ================================================================
    # TEMPORAL PATTERNS
    # ================================================================
    if 'date_created' in merged.columns:
        try:
            merged["month"] = pd.to_datetime(merged["date_created"], errors="coerce").dt.to_period("M")
            if not merged["month"].isna().all():
                print("\n" + "=" * 70)
                print("TEMPORAL PATTERNS (Topic × Sentiment over Time)")
                print("=" * 70)

                report.append("=" * 70)
                report.append("Temporal Analysis")
                report.append("=" * 70)
                report.append("")

                # Monthly sentiment by topic
                monthly_topic_sentiment = merged.groupby(['month', 'dominant_topic'])['compound'].mean().unstack(fill_value=np.nan)

                print("\nMonthly Sentiment by Topic:")
                print(monthly_topic_sentiment.round(4).to_string())

                report.append("Monthly Average Sentiment by Topic:")
                report.append(monthly_topic_sentiment.round(4).to_string())
                report.append("")
        except Exception as e:
            print(f"  (Skipping temporal analysis: {e})")

    # ================================================================
    # KEY INSIGHTS
    # ================================================================
    print("\n" + "=" * 70)
    print("KEY INSIGHTS FOR RQ3")
    print("=" * 70)

    report.append("=" * 70)
    report.append("Key Insights Summary")
    report.append("=" * 70)
    report.append("")

    # Calculate overall statistics
    num_topics = int(merged_clean['dominant_topic'].nunique())
    overall_positive_pct = (merged['sentiment_label'] == 'Positive').sum() / len(merged) * 100
    overall_negative_pct = (merged['sentiment_label'] == 'Negative').sum() / len(merged) * 100

    insights = []
    insights.append(f"1. Thematic Diversity: {num_topics} distinct themes identified")
    insights.append(f"2. Overall Sentiment: {overall_positive_pct:.1f}% positive, {overall_negative_pct:.1f}% negative")
    insights.append(f"3. Most Concerning: {most_negative_label} (Topic {most_negative_topic})")
    insights.append(f"4. Most Optimistic: {most_positive_label} (Topic {most_positive_topic})")

    # Topic variation
    sentiment_range = topic_means.max() - topic_means.min()
    insights.append(f"5. Sentiment Variation: {sentiment_range:.4f} range across topics")

    print("\n" + "\n".join(insights))
    report.extend(insights)
    report.append("")

    # Save report
    with open(REPORT_TXT, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report))
    print(f"\n✅ Cross-analysis report saved to: {REPORT_TXT}")

    print("\n" + "=" * 70)
    print("✅ ENHANCED CROSS-ANALYSIS COMPLETE")
    print("=" * 70)
    print("\nKey outputs:")
    print(f"  • {OUTPUT_CSV} - Merged dataset")
    print(f"  • {REPORT_TXT} - Complete analysis report")
    print("\nYou now have all outputs for Results & Discussion!")


if __name__ == "__main__":
    main()