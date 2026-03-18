"""
LDA Topic Modeling Script (Enhanced for Research Questions)
Input:  reddit_preprocessed_lda.csv
Output: lda_topics.txt, lda_coherence_scores.csv,
        reddit_lda_with_topics.csv, lda_topic_analysis.txt,
        lda_visualization_data.csv
"""

import pandas as pd
import json
import numpy as np
from gensim import corpora
from gensim.models import LdaModel, CoherenceModel
from collections import Counter, defaultdict

INPUT_CSV  = "reddit_preprocessed_lda_balanced.csv"  # Updated to use balanced preprocessing
TOPICS_TXT = "lda_topics.txt"
COHERENCE_CSV = "lda_coherence_scores.csv"
OUTPUT_CSV = "reddit_lda_with_topics.csv"
ANALYSIS_TXT = "lda_topic_analysis.txt"
VIZ_CSV = "lda_visualization_data.csv"

NUM_TOPICS_RANGE = range(3, 13)  # Test 3–12 topics (expanded range)
NUM_WORDS = 20                   # Top words per topic (increased for better interpretation)


def load_tokens():
    df = pd.read_csv(INPUT_CSV)
    tokens = df["lda_tokens"].apply(json.loads)
    return df, tokens.tolist()


def compute_coherence(dictionary, corpus, texts):
    coherence_scores = []
    models = {}
    for k in NUM_TOPICS_RANGE:
        print(f"  Training model with {k} topics...")
        lda = LdaModel(
            corpus=corpus,
            id2word=dictionary,
            num_topics=k,
            random_state=42,
            passes=10,
            alpha='auto',
            eta='auto'
        )
        coherence_model = CoherenceModel(
            model=lda,
            texts=texts,
            dictionary=dictionary,
            coherence="c_v",
        )
        score = coherence_model.get_coherence()
        coherence_scores.append((k, score))
        models[k] = lda
        print(f"    Coherence (c_v): {score:.4f}")
    return coherence_scores, models


def get_dominant_topic(lda_model, corpus):
    """Return dominant topic index and its probability for every document."""
    dominant_topics = []
    topic_confidences = []
    topic_distributions = []

    for bow in corpus:
        topic_dist = lda_model.get_document_topics(bow, minimum_probability=0.0)
        topic_dist = sorted(topic_dist, key=lambda x: x[1], reverse=True)

        dominant_topics.append(topic_dist[0][0])
        topic_confidences.append(round(topic_dist[0][1], 4))
        topic_distributions.append(topic_dist)

    return dominant_topics, topic_confidences, topic_distributions


def get_topic_keywords(lda_model, num_words=NUM_WORDS):
    """Return a clean comma-separated keyword string per topic."""
    topic_keywords = {}
    for idx in range(lda_model.num_topics):
        words = lda_model.show_topic(idx, topn=num_words)
        topic_keywords[idx] = ", ".join([w for w, _ in words])
    return topic_keywords


def interpret_topics(lda_model, topic_keywords):
    """Provide human-readable interpretations of topics based on keywords"""
    interpretations = {}

    for idx in range(lda_model.num_topics):
        words = topic_keywords[idx].split(", ")[:10]  # Top 10 words
        words_str = ", ".join(words)

        # This is a template - adjust based on actual topics discovered
        interpretations[idx] = {
            'keywords': words_str,
            'interpretation': f'Topic {idx}: {words_str}',  # Will be manually refined
            'theme': 'Auto-detected theme'  # Placeholder
        }

    return interpretations


def calculate_topic_diversity(lda_model, topn=25):
    """Calculate topic diversity score (unique words / total words)"""
    all_words = set()
    total_words = 0

    for idx in range(lda_model.num_topics):
        words = [w for w, _ in lda_model.show_topic(idx, topn=topn)]
        all_words.update(words)
        total_words += len(words)

    diversity = len(all_words) / total_words if total_words > 0 else 0
    return diversity


def analyze_topic_overlap(lda_model, topn=10):
    """Analyze overlap between topics"""
    topic_words = {}
    for idx in range(lda_model.num_topics):
        words = set([w for w, _ in lda_model.show_topic(idx, topn=topn)])
        topic_words[idx] = words

    overlaps = []
    for i in range(lda_model.num_topics):
        for j in range(i+1, lda_model.num_topics):
            overlap = len(topic_words[i] & topic_words[j])
            if overlap > 0:
                overlaps.append((i, j, overlap))

    return overlaps


def main():
    print("=" * 70)
    print("LDA TOPIC MODELING - Enhanced for Research Questions")
    print("=" * 70)

    print("\nLoading tokens...")
    df, texts = load_tokens()

    print("Building dictionary...")
    dictionary = corpora.Dictionary(texts)

    print(f"  Original vocabulary size: {len(dictionary)}")

    print("Filtering extremes (no_below=5, no_above=0.5)...")
    dictionary.filter_extremes(no_below=5, no_above=0.5)
    print(f"  Filtered vocabulary size: {len(dictionary)}")

    corpus = [dictionary.doc2bow(text) for text in texts]

    # Initialize analysis report
    analysis_report = []
    analysis_report.append("=" * 70)
    analysis_report.append("LDA TOPIC MODELING - ANALYSIS REPORT")
    analysis_report.append("=" * 70)
    analysis_report.append("")

    # ================================================================
    # MODEL SELECTION: Coherence Sweep
    # ================================================================
    print("\n" + "=" * 70)
    print("MODEL SELECTION: Coherence Sweep")
    print("=" * 70)

    analysis_report.append("=" * 70)
    analysis_report.append("Model Selection Process")
    analysis_report.append("=" * 70)
    analysis_report.append("")

    coherence_scores, models = compute_coherence(dictionary, corpus, texts)

    coherence_df = pd.DataFrame(coherence_scores, columns=["num_topics", "coherence"])
    coherence_df.to_csv(COHERENCE_CSV, index=False)
    print(f"\n✅ Coherence scores saved to: {COHERENCE_CSV}")

    analysis_report.append("Coherence Scores (c_v):")
    for k, score in coherence_scores:
        analysis_report.append(f"  {k} topics: {score:.4f}")
    analysis_report.append("")

    best_k = max(coherence_scores, key=lambda x: x[1])[0]
    best_score = max(coherence_scores, key=lambda x: x[1])[1]
    print(f"\n✅ Optimal number of topics: {best_k} (c_v = {best_score:.4f})")

    analysis_report.append(f"Selected Model: {best_k} topics (coherence = {best_score:.4f})")
    analysis_report.append("")

    # ================================================================
    # FINAL MODEL
    # ================================================================
    print(f"\n" + "=" * 70)
    print(f"FINAL MODEL: Training with {best_k} topics")
    print("=" * 70)

    lda_model = LdaModel(
        corpus=corpus,
        id2word=dictionary,
        num_topics=best_k,
        random_state=42,
        passes=15,
        alpha='auto',
        eta='auto'
    )

    # ================================================================
    # RQ2: TOPIC DISCOVERY AND INTERPRETATION
    # ================================================================
    print("\n" + "=" * 70)
    print("RQ2: DOMINANT THEMES AND SUBTOPICS")
    print("=" * 70)

    analysis_report.append("=" * 70)
    analysis_report.append("RESEARCH QUESTION 2: Topic Analysis")
    analysis_report.append("=" * 70)
    analysis_report.append("")

    topic_keywords = get_topic_keywords(lda_model, NUM_WORDS)
    interpretations = interpret_topics(lda_model, topic_keywords)

    print("\nDiscovered Topics:")
    with open(TOPICS_TXT, "w", encoding="utf-8") as f:
        f.write(f"LDA Topic Model Results\n")
        f.write(f"Optimal topics: {best_k} (coherence c_v = {best_score:.4f})\n")
        f.write(f"{'='*70}\n\n")

        for idx in range(best_k):
            topic_words = lda_model.show_topic(idx, topn=NUM_WORDS)

            print(f"\nTopic {idx}:")
            print(f"  Keywords: {topic_keywords[idx]}")
            print(f"  Top 5 weighted: {', '.join([f'{w}({p:.3f})' for w, p in topic_words[:5]])}")

            f.write(f"Topic {idx}:\n")
            f.write(f"  Keywords: {topic_keywords[idx]}\n")
            f.write(f"  Weighted terms:\n")
            for word, prob in topic_words:
                f.write(f"    {word}: {prob:.4f}\n")
            f.write("\n")

            analysis_report.append(f"Topic {idx}:")
            analysis_report.append(f"  {topic_keywords[idx]}")
            analysis_report.append("")

    print(f"\n✅ Topics saved to: {TOPICS_TXT}")

    # ================================================================
    # TOPIC QUALITY METRICS
    # ================================================================
    print("\n" + "=" * 70)
    print("TOPIC QUALITY METRICS")
    print("=" * 70)

    analysis_report.append("=" * 70)
    analysis_report.append("Topic Quality Metrics")
    analysis_report.append("=" * 70)
    analysis_report.append("")

    # Topic diversity
    diversity = calculate_topic_diversity(lda_model, topn=25)
    print(f"\nTopic Diversity Score: {diversity:.4f}")
    print("  (Higher is better; 1.0 = perfect diversity, no overlap)")

    analysis_report.append(f"Topic Diversity: {diversity:.4f}")
    analysis_report.append("  Interpretation: " +
                          ("High diversity - topics are distinct" if diversity > 0.8
                           else "Moderate diversity - some topic overlap" if diversity > 0.6
                           else "Low diversity - significant topic overlap"))
    analysis_report.append("")

    # Topic overlap analysis
    overlaps = analyze_topic_overlap(lda_model, topn=10)
    if overlaps:
        print(f"\nTopic Overlap (top 10 words):")
        analysis_report.append("Topic Overlap Analysis:")
        for i, j, overlap in overlaps:
            print(f"  Topics {i} & {j}: {overlap} shared words")
            analysis_report.append(f"  Topics {i} & {j}: {overlap} shared words")
    else:
        print("\n✅ No significant topic overlap detected")
        analysis_report.append("No significant topic overlap detected")
    analysis_report.append("")

    # ================================================================
    # DOCUMENT-TOPIC ASSIGNMENT
    # ================================================================
    print("\n" + "=" * 70)
    print("DOCUMENT-TOPIC ASSIGNMENT")
    print("=" * 70)

    dominant_topics, topic_confidences, topic_distributions = get_dominant_topic(lda_model, corpus)

    df["dominant_topic"]    = dominant_topics
    df["topic_confidence"]  = topic_confidences
    df["topic_keywords"]    = df["dominant_topic"].map(topic_keywords)

    # ================================================================
    # TOPIC DISTRIBUTION ANALYSIS
    # ================================================================
    print("\n" + "=" * 70)
    print("TOPIC DISTRIBUTION ACROSS DATASET")
    print("=" * 70)

    analysis_report.append("=" * 70)
    analysis_report.append("Topic Distribution")
    analysis_report.append("=" * 70)
    analysis_report.append("")

    topic_counts = df["dominant_topic"].value_counts().sort_index()

    print("\nDocument Count per Topic:")
    analysis_report.append("Documents per Topic:")
    for topic_id, count in topic_counts.items():
        pct = count / len(df) * 100
        keywords_short = topic_keywords[topic_id].split(", ")[:5]
        keywords_str = ", ".join(keywords_short)

        print(f"  Topic {topic_id} ({keywords_str}...)")
        print(f"    {count} documents ({pct:.1f}%)")

        analysis_report.append(f"  Topic {topic_id}: {count} docs ({pct:.1f}%)")
        analysis_report.append(f"    Keywords: {topic_keywords[topic_id]}")
    analysis_report.append("")

    # Average confidence per topic
    avg_confidence = df.groupby('dominant_topic')['topic_confidence'].mean().round(4)
    print("\nAverage Topic Confidence:")
    analysis_report.append("Average Assignment Confidence per Topic:")
    for topic_id, conf in avg_confidence.items():
        print(f"  Topic {topic_id}: {conf:.4f}")
        analysis_report.append(f"  Topic {topic_id}: {conf:.4f}")
    analysis_report.append("")

    # ================================================================
    # TOPIC BY SUBREDDIT
    # ================================================================
    if "subreddit" in df.columns:
        print("\n" + "=" * 70)
        print("TOPIC DISTRIBUTION BY SUBREDDIT")
        print("=" * 70)

        analysis_report.append("=" * 70)
        analysis_report.append("Topic Distribution by Subreddit")
        analysis_report.append("=" * 70)
        analysis_report.append("")

        sub_topic = (
            df.groupby("subreddit")["dominant_topic"]
            .value_counts(normalize=True)
            .mul(100)
            .round(2)
            .rename("pct")
            .reset_index()
        )

        print("\nDominant Topics per Subreddit:")
        for subreddit in df['subreddit'].unique():
            sub_data = sub_topic[sub_topic['subreddit'] == subreddit].nlargest(3, 'pct')
            print(f"\n  r/{subreddit}:")
            analysis_report.append(f"\nr/{subreddit}:")
            for _, row in sub_data.iterrows():
                topic_id = row['dominant_topic']
                keywords_short = ", ".join(topic_keywords[topic_id].split(", ")[:3])
                print(f"    Topic {topic_id} ({keywords_short}...): {row['pct']:.1f}%")
                analysis_report.append(f"  Topic {topic_id}: {row['pct']:.1f}%")
        analysis_report.append("")

    # ================================================================
    # TOPIC BY POST TYPE
    # ================================================================
    if "type" in df.columns:
        print("\n" + "=" * 70)
        print("TOPIC DISTRIBUTION BY POST TYPE")
        print("=" * 70)

        analysis_report.append("=" * 70)
        analysis_report.append("Topic Distribution by Type (Post vs Comment)")
        analysis_report.append("=" * 70)
        analysis_report.append("")

        type_topic = (
            df.groupby("type")["dominant_topic"]
            .value_counts(normalize=True)
            .mul(100)
            .round(2)
            .rename("pct")
            .reset_index()
        )

        print("\nTopic Distribution:")
        print(type_topic.to_string(index=False))

        for content_type in df['type'].unique():
            analysis_report.append(f"\n{content_type.capitalize()}s:")
            type_data = type_topic[type_topic['type'] == content_type].nlargest(3, 'pct')
            for _, row in type_data.iterrows():
                analysis_report.append(f"  Topic {row['dominant_topic']}: {row['pct']:.1f}%")
        analysis_report.append("")

    # ================================================================
    # TEMPORAL TOPIC EVOLUTION
    # ================================================================
    if "date_created" in df.columns:
        try:
            df["month"] = pd.to_datetime(df["date_created"], errors="coerce").dt.to_period("M")
            if not df["month"].isna().all():
                print("\n" + "=" * 70)
                print("TEMPORAL TOPIC EVOLUTION")
                print("=" * 70)

                analysis_report.append("=" * 70)
                analysis_report.append("Temporal Topic Evolution")
                analysis_report.append("=" * 70)
                analysis_report.append("")

                monthly_topics = (
                    df.groupby(["month", "dominant_topic"])
                    .size()
                    .unstack(fill_value=0)
                )

                print("\nTopic Prevalence Over Time:")
                print(monthly_topics.to_string())

                analysis_report.append("Monthly Topic Distribution:")
                analysis_report.append(monthly_topics.to_string())
                analysis_report.append("")
        except Exception as e:
            print(f"  (Skipping temporal analysis: {e})")

    # ================================================================
    # SAVE OUTPUTS
    # ================================================================
    df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
    print(f"\n✅ Full dataset with topics saved to: {OUTPUT_CSV}")

    # Save analysis report
    with open(ANALYSIS_TXT, 'w', encoding='utf-8') as f:
        f.write('\n'.join(analysis_report))
    print(f"✅ Analysis report saved to: {ANALYSIS_TXT}")

    # ================================================================
    # PREPARE VISUALIZATION DATA
    # ================================================================
    viz_data = []

    # Topic distribution
    for topic_id, count in topic_counts.items():
        viz_data.append({
            'chart_type': 'topic_distribution',
            'topic_id': topic_id,
            'keywords': topic_keywords[topic_id],
            'doc_count': count,
            'percentage': count / len(df) * 100
        })

    # Coherence scores
    for k, score in coherence_scores:
        viz_data.append({
            'chart_type': 'coherence_scores',
            'num_topics': k,
            'coherence': score
        })

    # Subreddit-topic distribution
    if 'subreddit' in df.columns:
        for _, row in sub_topic.iterrows():
            viz_data.append({
                'chart_type': 'subreddit_topics',
                'subreddit': row['subreddit'],
                'topic_id': row['dominant_topic'],
                'percentage': row['pct']
            })

    pd.DataFrame(viz_data).to_csv(VIZ_CSV, index=False)
    print(f"✅ Visualization data saved to: {VIZ_CSV}")

    # ================================================================
    # RESEARCH INTERPRETATION GUIDE
    # ================================================================
    print("\n" + "=" * 70)
    print("RESEARCH INTERPRETATION GUIDE")
    print("=" * 70)

    print(f"\nFor RQ2 (Dominant Themes):")
    print(f"  • {best_k} distinct topics identified")
    print(f"  • Topic coherence: {best_score:.4f} (higher = more interpretable)")
    print(f"  • Most prevalent topic: Topic {topic_counts.idxmax()} ({topic_counts.max()/len(df)*100:.1f}% of docs)")
    print(f"  • Topics represent different aspects of AI-software engineering discourse")

    print(f"\nFor RQ3 (Public Perceptions):")
    print(f"  • Combine with VADER sentiment to see which topics are positive/negative")
    print(f"  • Compare career-focused (cscareerquestions) vs tech (programming) subreddits")
    print(f"  • Examine topic evolution over time for changing concerns")

    print(f"\nFor Results & Discussion:")
    print(f"  • Manually label topics with interpretive names based on keywords")
    print(f"  • Use lda_topic_analysis.txt for detailed topic descriptions")
    print(f"  • Cross-reference with VADER results for sentiment-topic analysis")

    # ================================================================
    # CROSS-ANALYSIS INSTRUCTIONS
    # ================================================================
    print("\n" + "=" * 70)
    print("NEXT STEP: CROSS-ANALYSIS WITH VADER")
    print("=" * 70)
    print("\nTo merge sentiment and topics:")
    print("  1. Load both datasets:")
    print("     vader_df = pd.read_csv('reddit_vader_results.csv')")
    print("     lda_df = pd.read_csv('reddit_lda_with_topics.csv')")
    print("")
    print("  2. Merge on document ID:")
    print("     # Ensure both have same index/ID column")
    print("     merged = pd.merge(vader_df, lda_df[['dominant_topic', 'topic_keywords', 'topic_confidence']], ")
    print("                      left_index=True, right_index=True)")
    print("")
    print("  3. Analyze sentiment by topic:")
    print("     topic_sentiment = merged.groupby('dominant_topic')['compound'].agg(['mean', 'std', 'count'])")
    print("     print(topic_sentiment)")
    print("")
    print("  4. Find sentiment patterns:")
    print("     for topic_id in range(best_k):")
    print("         topic_data = merged[merged['dominant_topic'] == topic_id]")
    print("         sentiment_dist = topic_data['sentiment_label'].value_counts(normalize=True)")
    print("         print(f'Topic {topic_id}: {sentiment_dist.to_dict()}')")

    print("\n" + "=" * 70)
    print("✅ LDA ANALYSIS COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()