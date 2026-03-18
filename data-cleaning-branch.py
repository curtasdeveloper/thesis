"""
Reddit Data Cleaning Script (Branch-friendly for VADER + LDA)
Cleans scraped Reddit data while preserving sentiment cues for VADER.

Key change vs your current data-cleaning.py:
- Emojis and text emoticons are NOT removed by default.
  (LDA branch removes them later in its preprocessing.)

Based on your original cleaning pipeline structure, but adjusted for dual-branch preprocessing.
"""

import pandas as pd
import re
from datetime import datetime
import html
from pathlib import Path

# ============================================================================
# CONFIGURATION
# ============================================================================

INPUT_CSV = "reddit_output.csv"         # Your scraped data file
OUTPUT_CSV = "reddit_cleaned.csv"       # Cleaned output file (used by both branches)
REPORT_FILE = "cleaning_report.txt"

MIN_POST_WORDS = 10
MIN_COMMENT_WORDS = 10

REMOVE_QUOTE_MARKERS = True

# ✅ IMPORTANT for VADER: keep these cues in the cleaned data
REMOVE_EMOJIS = False
REMOVE_EMOTICONS = False

BOT_KEYWORDS = [
    'i am a bot',
    'this action was performed automatically',
    "i'm a bot",
    'beep boop',
    'contact the moderators',
    '/r/transcribersofreddit',
]

SPAM_KEYWORDS = [
    'check out my course',
    'link in bio',
    'click here',
    'buy now',
    'limited time offer',
    'dm me',
    'check my profile',
    'visit my website',
    'subscribe to my channel',
    'follow me on',
]


def preprocess_text(text: str) -> str:
    if pd.isna(text):
        return ""

    text = html.unescape(text)

    text = (text.replace('&gt;', '>')
                .replace('&lt;', '<')
                .replace('&amp;', '&')
                .replace('&nbsp;', ' ')
                .replace('&quot;', '"')
                .replace('&#x200B;', '')
                .replace('&apos;', "'")
                .replace('&#39;', "'")
                .replace('&#x27;', "'"))

    text = re.sub(r'&#(\d+);', lambda m: chr(int(m.group(1))), text)
    text = re.sub(r'&#x([0-9a-fA-F]+);', lambda m: chr(int(m.group(1), 16)), text)

    # remove HTML tags
    text = re.sub(r'<[^>]+>', '', text)

    # remove markdown formatting (keep the words)
    text = re.sub(r'\*\*([^\*]+)\*\*', r'\1', text)
    text = re.sub(r'__([^_]+)__', r'\1', text)
    text = re.sub(r'\*([^\*]+)\*', r'\1', text)
    text = re.sub(r'_([^_]+)_', r'\1', text)
    text = re.sub(r'~~([^~]+)~~', r'\1', text)

    # optional: remove leading quote markers
    if REMOVE_QUOTE_MARKERS:
        text = re.sub(r'^>+\s*', '', text, flags=re.MULTILINE)

    # optional emoticon removal (OFF by default)
    if REMOVE_EMOTICONS:
        emoticon_pattern = r'(?::|;|=)(?:-)?(?:\)|D|\(|P|p|O|o|\||\\|/|3|\*|@|\$)(?:\s|$)'
        text = re.sub(emoticon_pattern, ' ', text)
        text = re.sub(r'(?:\(|D):(?:\s|$)', ' ', text)
        text = re.sub(r'\b(?:[xX]D+|T_T|\^_\^|>_<|O_O|o_o|-_-|=_=|\^\^)\b', ' ', text)

    # optional emoji removal (OFF by default)
    if REMOVE_EMOJIS:
        emoji_pattern = re.compile(
            "["
            "\U0001F600-\U0001F64F"
            "\U0001F300-\U0001F5FF"
            "\U0001F680-\U0001F6FF"
            "\U0001F1E0-\U0001F1FF"
            "\U00002702-\U000027B0"
            "\U000024C2-\U0001F251"
            "\U0001F900-\U0001F9FF"
            "\U0001FA00-\U0001FA6F"
            "\U0001FA70-\U0001FAFF"
            "\U00002600-\U000026FF"
            "\U00002700-\U000027BF"
            "]+",
            flags=re.UNICODE
        )
        text = emoji_pattern.sub(' ', text)

    # whitespace normalize
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = text.replace('\t', ' ')
    text = re.sub(r' {2,}', ' ', text)
    return text.strip()


def count_words(text: str) -> int:
    if pd.isna(text) or not text:
        return 0
    words = text.split()
    actual = [w for w in words if re.search(r'[a-zA-Z0-9]', w)]
    return len(actual)


def load_data(filename: str) -> pd.DataFrame:
    print(f"📂 Loading data from: {filename}")
    df = pd.read_csv(filename)
    print(f"✅ Loaded {len(df)} rows")

    # Validate date range if available
    if 'date_created' in df.columns:
        try:
            dates = pd.to_datetime(df['date_created'], errors='coerce')
            if not dates.isna().all():
                print(f"   📅 Date range: {dates.min()} to {dates.max()}")
        except:
            pass

    print("🔧 Standardizing text (HTML decode + markdown cleanup + whitespace normalize)...")
    df["text_content"] = df["text_content"].apply(preprocess_text)
    print("✅ Text standardization complete")
    return df


def remove_deleted_removed(df: pd.DataFrame) -> pd.DataFrame:
    print("\n🧹 Removing [deleted] and [removed] content...")
    initial = len(df)
    df = df[~df["text_content"].str.contains(r"\[deleted\]|\[removed\]", case=False, na=False, regex=True)]
    print(f"   Removed: {initial - len(df)} rows")
    return df


def remove_short_content(df: pd.DataFrame) -> pd.DataFrame:
    print(f"\n🧹 Removing short content (posts < {MIN_POST_WORDS} words, comments < {MIN_COMMENT_WORDS} words)...")
    initial = len(df)
    df["word_count"] = df["text_content"].apply(count_words)

    short_posts = (df["type"] == "post") & (df["word_count"] < MIN_POST_WORDS)
    short_comments = (df["type"] == "comment") & (df["word_count"] < MIN_COMMENT_WORDS)

    df = df[~(short_posts | short_comments)].drop(columns=["word_count"])
    print(f"   Removed: {initial - len(df)} rows")
    return df


def is_low_quality_comment(text: str) -> bool:
    if pd.isna(text):
        return False
    t = text.strip().lower()
    low = {
        'this','lol','lmao','lmfao','haha','hahaha','same','yep','nope','yeah','yes','no',
        'true','false','ok','okay','k','nice','cool','wow','omg','wtf','bruh','^','^^',
        'up','upvoted','underrated','came here to say this','beat me to it',
    }
    if t in low:
        return True
    if re.match(r'^[^\w\s]+$', t):
        return True
    return False


def remove_low_quality_comments(df: pd.DataFrame) -> pd.DataFrame:
    print("\n🧹 Removing low-quality comments (e.g., 'lol', 'this', '^')...")
    initial = len(df)
    df["is_low_quality"] = df.apply(
        lambda row: is_low_quality_comment(row["text_content"]) if row["type"] == "comment" else False,
        axis=1
    )
    df = df[~df["is_low_quality"]].drop(columns=["is_low_quality"])
    print(f"   Removed: {initial - len(df)} rows")
    return df


def is_bot_content(text: str) -> bool:
    if pd.isna(text):
        return False
    t = text.lower()
    return any(k in t for k in BOT_KEYWORDS)


def remove_bots(df: pd.DataFrame) -> pd.DataFrame:
    print("\n🧹 Removing bot content...")
    initial = len(df)
    df["is_bot"] = df["text_content"].apply(is_bot_content)
    df = df[~df["is_bot"]].drop(columns=["is_bot"])
    print(f"   Removed: {initial - len(df)} rows")
    return df


def is_english(text: str) -> bool:
    if pd.isna(text) or len(text) < 10:
        return True
    ascii_chars = sum(1 for c in text if ord(c) < 128)
    if ascii_chars / len(text) > 0.8:
        return True
    common = ['the','is','are','was','were','a','an','and','or','but','in','on','at','to','for','of','with']
    t = f" {text.lower()} "
    hits = sum(1 for w in common if f" {w} " in t)
    return hits >= 2


def remove_non_english(df: pd.DataFrame) -> pd.DataFrame:
    print("\n🧹 Removing non-English content...")
    initial = len(df)
    df["is_english"] = df["text_content"].apply(is_english)
    df = df[df["is_english"]].drop(columns=["is_english"])
    print(f"   Removed: {initial - len(df)} rows")
    return df


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    print("\n🧹 Removing exact duplicates...")
    initial = len(df)
    df = df.drop_duplicates(subset=["text_content"], keep="first")
    print(f"   Removed: {initial - len(df)} rows")
    return df


def is_spam(text: str) -> bool:
    if pd.isna(text):
        return False
    t = text.lower()
    if any(k in t for k in SPAM_KEYWORDS):
        return True
    url_count = len(re.findall(r'http[s]?://\S+', text))
    if url_count > 3:
        return True
    if len(text) > 20:
        caps_ratio = sum(1 for c in text if c.isupper()) / len(text)
        if caps_ratio > 0.5:
            return True
    return False


def remove_spam(df: pd.DataFrame) -> pd.DataFrame:
    print("\n🧹 Removing spam content...")
    initial = len(df)
    df["is_spam"] = df["text_content"].apply(is_spam)
    df = df[~df["is_spam"]].drop(columns=["is_spam"])
    print(f"   Removed: {initial - len(df)} rows")
    return df


def is_mostly_code(text: str) -> bool:
    if pd.isna(text) or len(text) < 50:
        return False
    patterns = [
        r'```',
        r'`[^`]+`',
        r'def |class |import |function|const |let |var |public |private',
        r'[{}\[\]();]',
        r'//|/\*|\*/|<!--',
    ]
    score = sum(len(re.findall(p, text)) for p in patterns)
    density = (score / len(text)) * 100 if len(text) else 0
    return density > 5


def remove_mostly_code(df: pd.DataFrame) -> pd.DataFrame:
    print("\n🧹 Removing posts that are mostly code...")
    initial = len(df)
    df["is_code"] = df.apply(lambda r: is_mostly_code(r["text_content"]) if r["type"] == "post" else False, axis=1)
    df = df[~df["is_code"]].drop(columns=["is_code"])
    print(f"   Removed: {initial - len(df)} rows")
    return df


def save_report(stats: dict, filename: str, df: pd.DataFrame) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    post_count = len(df[df['type'] == 'post'])
    comment_count = len(df[df['type'] == 'comment'])
    subreddit_count = df['subreddit'].nunique() if 'subreddit' in df.columns else 0

    report = f"""
{'='*70}
REDDIT DATA CLEANING REPORT (Branch-friendly)
Generated: {ts}
{'='*70}

ORIGINAL DATASET:
  Total rows: {stats['original_rows']:,}

CLEANED DATASET:
  Total rows:  {stats['cleaned_rows']:,}
  Posts:       {post_count:,}
  Comments:    {comment_count:,}
  Subreddits:  {subreddit_count}

REMOVED:
  Total:       {stats['removed_rows']:,} ({stats['removal_percentage']:.2f}%)

IMPORTANT NOTES:
  ✅ Emojis/emoticons preserved (for VADER sentiment analysis)
  ✅ Punctuation preserved (for VADER sentiment cues)
  ➡️ LDA preprocessing will remove these in its separate pipeline

NEXT STEPS:
  1. Run data-preprocessing-vader.py for sentiment analysis
  2. Run data-preprocessing-lda.py for topic modeling
  
OUTPUT FILES:
  - {OUTPUT_CSV} (cleaned base dataset)
  - {REPORT_FILE} (this report)
""".strip()
    Path(filename).write_text(report, encoding="utf-8")


def main():
    print("=" * 70)
    print("🧹 CLEANING (Branch-friendly)")
    print("=" * 70)

    df = load_data(INPUT_CSV)
    original = df.copy()

    df = remove_deleted_removed(df)
    df = remove_short_content(df)
    df = remove_low_quality_comments(df)
    df = remove_bots(df)
    df = remove_non_english(df)
    df = remove_duplicates(df)
    df = remove_spam(df)
    df = remove_mostly_code(df)

    stats = {
        "original_rows": len(original),
        "cleaned_rows": len(df),
        "removed_rows": len(original) - len(df),
        "removal_percentage": ((len(original) - len(df)) / len(original) * 100) if len(original) else 0,
    }

    df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
    save_report(stats, REPORT_FILE, df)

    print(f"✅ Saved cleaned data: {OUTPUT_CSV}")
    print(f"📄 Saved report: {REPORT_FILE}")
    print("➡️ Next: run data-preprocessing-vader.py OR data-preprocessing-lda.py")


if __name__ == "__main__":
    main()