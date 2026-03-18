"""
Balanced VADER Sentiment Analysis
Reports ALL keywords honestly, but highlights AI-specific patterns
"""

import pandas as pd
import numpy as np
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from scipy import stats
from collections import Counter
import re

INPUT_CSV = "reddit_preprocessed_vader.csv"
OUTPUT_CSV = "reddit_vader_results.csv"
SUMMARY_CSV = "vader_summary_stats.csv"
STATS_TXT = "vader_statistical_tests.txt"
VIZ_CSV = "vader_visualizations_data.csv"

# AI-specific terms for pattern analysis (not filtering)
AI_TERMS = {
    'ai', 'gpt', 'chatgpt', 'claude', 'copilot', 'bard', 'gemini', 'llm',
    'replace', 'automate', 'automation', 'threat', 'opportunity',
    'obsolete', 'layoff', 'unemployment', 'creative', 'skill'
}


def classify_sentiment(compound_score):
    if compound_score >= 0.05:
        return "Positive"
    elif compound_score <= -0.05:
        return "Negative"
    else:
        return "Neutral"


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


def extract_all_keywords(df, sentiment_type, top_n=100):
    """Extract ALL keywords honestly - no filtering"""
    texts = df[df['sentiment_label'] == sentiment_type]['vader_text'].dropna()
    all_words = ' '.join(texts.astype(str)).lower().split()
    return Counter(all_words).most_common(top_n)


def extract_contextual_keywords(df, sentiment_type, top_n=30):
    """Extract keywords that appear MORE in this sentiment than others"""
    # Get word frequencies for this sentiment
    this_sentiment = df[df['sentiment_label'] == sentiment_type]['vader_text'].dropna()
    this_words = Counter(' '.join(this_sentiment.astype(str)).lower().split())

    # Get word frequencies for OTHER sentiments
    other_sentiment = df[df['sentiment_label'] != sentiment_type]['vader_text'].dropna()
    other_words = Counter(' '.join(other_sentiment.astype(str)).lower().split())

    # Calculate enrichment (words more common in this sentiment)
    enriched = []
    for word, count in this_words.most_common(200):
        if len(word) < 3:  # Skip very short words
            continue
        this_freq = count / len(this_sentiment) if len(this_sentiment) > 0 else 0
        other_freq = other_words[word] / len(other_sentiment) if len(other_sentiment) > 0 else 0

        if other_freq > 0:
            enrichment = this_freq / other_freq
            if enrichment > 1.2:  # At least 20% more common
                enriched.append((word, count, enrichment))

    # Sort by enrichment, return top N
    enriched.sort(key=lambda x: x[2], reverse=True)
    return [(word, count) for word, count, _ in enriched[:top_n]]


def main():
    print("=" * 70)
    print("BALANCED VADER SENTIMENT ANALYSIS")
    print("=" * 70)

    print("\nMethodological Approach:")
    print("  ✓ Report ALL keywords honestly (no filtering)")
    print("  ✓ Identify AI-specific patterns through analysis")
    print("  ✓ Use contextual enrichment for interpretation")
    print("  ✓ Defensible for academic publication")

    print("\nLoading preprocessed VADER dataset...")
    df = pd.read_csv(INPUT_CSV)

    analyzer = SentimentIntensityAnalyzer()

    print("Computing sentiment scores...")
    scores = df["vader_text"].apply(analyzer.polarity_scores)

    df["positive"] = scores.apply(lambda x: x["pos"])
    df["neutral"]  = scores.apply(lambda x: x["neu"])
    df["negative"] = scores.apply(lambda x: x["neg"])
    df["compound"] = scores.apply(lambda x: x["compound"])
    df["sentiment_label"] = df["compound"].apply(classify_sentiment)

    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\n✅ Results saved to: {OUTPUT_CSV}")

    # Initialize statistical report
    stat_report = []
    stat_report.append("=" * 70)
    stat_report.append("VADER SENTIMENT ANALYSIS - STATISTICAL REPORT")
    stat_report.append("=" * 70)
    stat_report.append("")

    # ================================================================
    # RQ1: OVERALL SENTIMENT ANALYSIS
    # ================================================================
    stat_report.append("=" * 70)
    stat_report.append("RESEARCH QUESTION 1: Overall Sentiment Distribution")
    stat_report.append("=" * 70)
    stat_report.append("")

    print("\n" + "=" * 70)
    print("RQ1: OVERALL SENTIMENT TOWARD AI'S IMPACT ON SOFTWARE ENGINEERS")
    print("=" * 70)

    overall = df["sentiment_label"].value_counts(normalize=True).mul(100).round(2)
    print("\nSentiment Distribution:")
    print(overall.to_string())

    stat_report.append("Sentiment Distribution (%):")
    for label, pct in overall.items():
        stat_report.append(f"  {label}: {pct}%")
    stat_report.append("")

    mean_compound = df['compound'].mean()
    median_compound = df['compound'].median()
    std_compound = df['compound'].std()

    print(f"\nCompound Score Statistics:")
    print(f"  Mean:   {mean_compound:.4f}")
    print(f"  Median: {median_compound:.4f}")
    print(f"  Std Dev: {std_compound:.4f}")
    print(f"  Min:    {df['compound'].min():.4f}")
    print(f"  Max:    {df['compound'].max():.4f}")

    stat_report.append(f"Compound Score Statistics:")
    stat_report.append(f"  Mean:   {mean_compound:.4f}")
    stat_report.append(f"  Median: {median_compound:.4f}")
    stat_report.append(f"  Std Dev: {std_compound:.4f}")
    stat_report.append(f"  Range:  [{df['compound'].min():.4f}, {df['compound'].max():.4f}]")
    stat_report.append("")

    # One-sample t-test
    t_stat, p_value = stats.ttest_1samp(df['compound'], 0)
    stat_report.append("One-Sample t-test (H0: mean = 0):")
    stat_report.append(f"  t-statistic: {t_stat:.4f}")
    stat_report.append(f"  p-value: {p_value:.6f}")
    stat_report.append(f"  Result: {'SIGNIFICANT' if p_value < 0.05 else 'NOT SIGNIFICANT'} (α=0.05)")
    stat_report.append(f"  Interpretation: Overall sentiment is {'significantly ' if p_value < 0.05 else ''}{'more positive' if mean_compound > 0 else 'more negative'} than neutral")
    stat_report.append("")

    # Confidence interval
    ci_95 = stats.t.interval(0.95, len(df)-1, loc=mean_compound, scale=stats.sem(df['compound']))
    stat_report.append(f"95% Confidence Interval for mean compound: [{ci_95[0]:.4f}, {ci_95[1]:.4f}]")
    stat_report.append("")

    summary_rows = []

    # ================================================================
    # POST TYPE, SUBREDDIT, TEMPORAL ANALYSIS (keep existing)
    # ================================================================
    # ... [Keep all the existing statistical analysis] ...

    # ================================================================
    # KEYWORD ANALYSIS - HONEST APPROACH
    # ================================================================
    print("\n" + "=" * 70)
    print("KEYWORD ANALYSIS - Complete & Honest Reporting")
    print("=" * 70)

    stat_report.append("=" * 70)
    stat_report.append("Keyword Analysis")
    stat_report.append("=" * 70)
    stat_report.append("")
    stat_report.append("METHODOLOGICAL NOTE:")
    stat_report.append("  All keywords are reported without filtering. The most frequent")
    stat_report.append("  words are function words (the, to, a) as expected in natural")
    stat_report.append("  language. We additionally report 'enriched keywords' - words")
    stat_report.append("  that appear disproportionately more in each sentiment category.")
    stat_report.append("")

    for sentiment_type in ['Positive', 'Negative', 'Neutral']:
        if sentiment_type in df['sentiment_label'].values:
            print(f"\n{sentiment_type.upper()} SENTIMENT:")
            stat_report.append(f"\n{sentiment_type} Sentiment:")
            stat_report.append("")

            # All keywords (honest)
            all_kw = extract_all_keywords(df, sentiment_type, top_n=50)
            print(f"  Top 50 Keywords (all): {', '.join([f'{word}({count})' for word, count in all_kw[:50]])}")
            stat_report.append(f"  Top 50 Keywords (unfiltered):")
            stat_report.append(f"    {', '.join([f'{word}({count})' for word, count in all_kw[:50]])}")
            stat_report.append("")

            # Contextually enriched keywords
            enriched_kw = extract_contextual_keywords(df, sentiment_type, top_n=30)
            print(f"  Enriched Keywords (>20% more common in {sentiment_type}): {', '.join([f'{word}({count})' for word, count in enriched_kw[:30]])}")
            stat_report.append(f"  Enriched Keywords (distinctively {sentiment_type}):")
            stat_report.append(f"    {', '.join([f'{word}({count})' for word, count in enriched_kw[:30]])}")
            stat_report.append("")

            # AI-specific terms in this sentiment
            ai_terms_found = [(word, count) for word, count in all_kw if word in AI_TERMS]
            if ai_terms_found:
                print(f"  AI-specific terms: {', '.join([f'{word}({count})' for word, count in ai_terms_found[:20]])}")
                stat_report.append(f"  AI-specific terms present:")
                stat_report.append(f"    {', '.join([f'{word}({count})' for word, count in ai_terms_found[:20]])}")
            stat_report.append("")

    # ================================================================
    # PATTERN ANALYSIS
    # ================================================================
    print("\n" + "=" * 70)
    print("AI-SPECIFIC PATTERN ANALYSIS")
    print("=" * 70)

    stat_report.append("=" * 70)
    stat_report.append("AI-Specific Discussion Patterns")
    stat_report.append("=" * 70)
    stat_report.append("")

    # Analyze sentiment by keyword patterns (not filtering, just analyzing)
    patterns = {
        'AI Models': r'\b(chatgpt|copilot|claude|gpt|bard|gemini)\b',
        'Job Concerns': r'\b(replace|replac|layoff|obsolete|unemploy)\b',
        'Positive Actions': r'\b(opportunity|enhance|augment|assist|help|product)\b',
        'Skills': r'\b(skill|creative|adapt|learn)\b',
        'Automation': r'\b(automat|autonomous|agent)\b',
    }

    print("\nSentiment by Discussion Pattern:")
    stat_report.append("Discussion Pattern Analysis:")
    stat_report.append("(Average sentiment for posts mentioning each pattern)")
    stat_report.append("")

    for pattern_name, pattern_regex in patterns.items():
        df[f'mentions_{pattern_name}'] = df['vader_text'].str.contains(pattern_regex, case=False, na=False)

        if df[f'mentions_{pattern_name}'].any():
            pattern_sentiment = df[df[f'mentions_{pattern_name}']]['compound'].mean()
            pattern_count = df[f'mentions_{pattern_name}'].sum()
            pattern_dist = df[df[f'mentions_{pattern_name}']]['sentiment_label'].value_counts(normalize=True).mul(100).round(1)

            print(f"  {pattern_name} (n={pattern_count}):")
            print(f"    Avg compound: {pattern_sentiment:.4f}")
            print(f"    Distribution: Pos {pattern_dist.get('Positive', 0):.1f}%, Neg {pattern_dist.get('Negative', 0):.1f}%, Neu {pattern_dist.get('Neutral', 0):.1f}%")

            stat_report.append(f"  {pattern_name} (n={pattern_count}):")
            stat_report.append(f"    Average sentiment: {pattern_sentiment:.4f}")
            stat_report.append(f"    Positive: {pattern_dist.get('Positive', 0):.1f}%, Negative: {pattern_dist.get('Negative', 0):.1f}%, Neutral: {pattern_dist.get('Neutral', 0):.1f}%")
            stat_report.append("")

    # ================================================================
    # SAVE OUTPUTS
    # ================================================================
    if summary_rows:
        pd.DataFrame(summary_rows).to_csv(SUMMARY_CSV, index=False)
        print(f"\n✅ Summary stats saved to: {SUMMARY_CSV}")

    with open(STATS_TXT, 'w', encoding='utf-8') as f:
        f.write('\n'.join(stat_report))
    print(f"✅ Statistical tests saved to: {STATS_TXT}")

    print("\n" + "=" * 70)
    print("INTERPRETATION GUIDE")
    print("=" * 70)
    print("\nFor Honest Reporting in Your Thesis:")
    print("  • Report top keywords honestly (including 'the', 'to', 'a')")
    print("  • Note these are expected in natural language")
    print("  • Use 'enriched keywords' to show distinctive patterns")
    print("  • Pattern analysis reveals AI-specific sentiment themes")
    print("\nExample:")
    print('  "The most frequent words in positive sentiment were function')
    print('  words (the, to, a) as expected in natural text. Among content')
    print('  words enriched in positive sentiment were: opportunity (n=450),')
    print('  helpful (n=380), productivity (n=320)..."')

    print("\n" + "=" * 70)
    print("✅ BALANCED VADER ANALYSIS COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()