import requests
from bs4 import BeautifulSoup
import pdfplumber
import re
import os
import nltk
import numpy as np
import argparse
from nltk.tokenize import sent_tokenize, word_tokenize
from gensim.models import Word2Vec
from gensim.models.phrases import Phrases, Phraser
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from urllib.parse import urljoin, urlparse
from collections import Counter

# =========================
# CLI
# =========================
parser = argparse.ArgumentParser()
parser.add_argument("--use_corpus", action="store_true")
args = parser.parse_args()

nltk.download('punkt', quiet=True)

# =========================
# CONFIG
# =========================
MAX_WORD_LEN = 20
MIN_FREQ = 3

STOPWORDS = set([
    "the","and","for","with","this","that","from","are","was",
    "have","has","had","will","shall","can","may","not",
    "iitj","www","http","https","com","edu","ac","in",
    "click","here","page","home","menu","list","call",
    "email","contact","info","information","link","links",
    "portal","login","copyright","reserved",
    "dot","org","html"
])

# =========================
# BOILERPLATE / JUNK WORDS
# =========================
REMOVE_PATTERNS = set([
    "important","cccd","recruitment","correspondence","rti",
    "tenders","techscape","old","website","nccr","reach",
    "repository","donations","policy","manager","feedback",
    "cert","nirf","internal","committee","intranet",
    "rights","reserved","designed","developed",
    "infrastructure","automation","nagaur","road",
    "rajasthan","india","enquiries","updated",
    "redirecttologinpage","arrow","downward"
])

# =========================
# EXPERIMENT CONFIG
# =========================
EXPERIMENTS = {
    "vector_sizes": [100, 300],
    "window_sizes": [3, 8],
    "negative_samples": [5, 15]
}

TARGET_WORDS = ["research", "student", "phd"]

# =========================
# LINKS
# =========================
web_links = [
    "https://www.iitj.ac.in/m/Index/main-departments?lg=en",
    "https://www.iitj.ac.in/Bachelor-of-Technology/en/Bachelor-of-Technology",
    "https://www.iitj.ac.in/Doctor-of-Philosophy/en/Doctor-of-Philosophy",
    "https://www.iitj.ac.in/office-of-research-development/en/office-of-research-and-development",
    "https://www.iitj.ac.in/m/Index/main-institute?lg=en",
    "https://www.iitj.ac.in/main/en/faculty-members",
    "https://www.iitj.ac.in/main/en/news",
    "https://www.iitj.ac.in/health-center/en/health-center",
    "https://www.iitj.ac.in/office-of-students/en/Facilities",
    "https://www.iitj.ac.in/m/Index/main-schools?lg=en",
    "https://www.iitj.ac.in/office-of-director/en/office-of-director",
    "https://www.iitj.ac.in/office-of-administration/en/office-of-administration",
    "https://www.iitj.ac.in/dia/en/dia",
    "http://swc.iitj.ac.in/",
    "https://www.iitj.ac.in/main/en/recruitments",
    "https://www.iitj.ac.in/m/Index/main-statutory%20bodies?lg=en",
    "https://www.iitj.ac.in/m/Index/main-key%20functionaries?lg=en",
    "https://www.iitj.ac.in/m/Index/main-various%20offices?lg=en",
    "https://www.iitj.ac.in/m/Index/main-centers?lg=en",
    "https://www.iitj.ac.in/office-of-registrar/en/office-of-registrar",
    "https://library.iitj.ac.in/",
    "https://alumni.iitj.ac.in/",
    "https://www.iitj.ac.in/aiot-fab-facility/en/aiot-fab-facility?",
    "https://www.iitj.ac.in/m/Index/main-infrastructure?lg=en",
    "https://www.iitj.ac.in/office-of-executive-education/en/office-of-executive-education"

]

pdf_links = [
    "https://iitj.ac.in/PageImages/Gallery/03-2025/4_Regulation_PG_2022-onwards_20022023.pdf",
    "https://iitj.ac.in/PageImages/Gallery/07-2025/CSE-Courses-Details.pdf"
]

HEADERS = {"User-Agent": "Mozilla/5.0"}

visited = set()
all_sentences = []

MAX_LINKS_PER_PAGE = 40
MAX_TOTAL_LINKS = 300

# =========================
# NORMALIZE
# =========================
def normalize(word):
    mapping = {
        "b.tech": "btech",
        "b_tech": "btech",
        "ph.d": "phd",
        "ph.d.": "phd",
        "ph.d._dual": "phd",
        "students": "student",
        "courses": "course",
        "examination": "exam"
    }
    return mapping.get(word, word)

# =========================
# VALIDATION
# =========================
def is_valid_text(text):
    words = text.split()
    return len(words) > 20

# =========================
# CLEANING HELPERS
# =========================
def is_junk_line(line):
    words = line.lower().split()
    if len(words) < 5:
        return True

    junk_count = sum(1 for w in words if w in REMOVE_PATTERNS)
    return (junk_count / len(words)) > 0.3


def is_title_line(line):
    words = line.split()

    # very short → likely heading
    if len(words) < 6:
        return True

    # repetitive words → menu/header
    if len(set(words)) < len(words) * 0.6:
        return True

    return False


def clean_raw_text(text):
    lines = text.split("\n")
    cleaned = []

    for line in lines:
        line = line.strip()

        if not line:
            continue

        if is_junk_line(line):
            continue

        if is_title_line(line):
            continue

        cleaned.append(line)

    return " ".join(cleaned)


# =========================
# PREPROCESS
# =========================
def preprocess(text):
    text = clean_raw_text(text)

    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text)

    if not is_valid_text(text):
        return []

    sentences = sent_tokenize(text)
    tokenized = []

    for sent in sentences:
        words = word_tokenize(sent)
        clean = []

        for w in words:
            w = normalize(w)

            if len(w) < 3 or len(w) > MAX_WORD_LEN:
                continue
            if w in STOPWORDS:
                continue
            if w in REMOVE_PATTERNS:
                continue

            clean.append(w)

        if len(clean) > 4:
            tokenized.append(clean)

    return tokenized

# =========================
# SCRAPING
# =========================
def is_valid_link(base, link):
    full_url = urljoin(base, link)
    parsed = urlparse(full_url)
    bad_keywords = ["login", "contact", "privacy", "calendar"]

    return (
        "iitj.ac.in" in parsed.netloc and
        full_url not in visited and
        not any(b in full_url.lower() for b in bad_keywords)
    )

def extract_links(soup, base_url):
    links = []
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if is_valid_link(base_url, href):
            links.append(urljoin(base_url, href))
    return links[:MAX_LINKS_PER_PAGE]

def scrape_and_process(url, depth=0):
    if url in visited or len(visited) >= MAX_TOTAL_LINKS:
        return

    print("Scraping:", url)
    visited.add(url)

    try:
        res = requests.get(url, headers=HEADERS, timeout=10)
        if "text/html" not in res.headers.get("Content-Type", ""):
            return

        soup = BeautifulSoup(res.text, "html.parser")

        for tag in soup([
            "script", "style", "nav", "footer", "header",
            "aside", "form", "noscript"
        ]):
            tag.decompose()

        text = soup.get_text(separator="\n")
        all_sentences.extend(preprocess(text))

        if depth == 0:
            for link in extract_links(soup, url):
                scrape_and_process(link, depth=2)

    except Exception as e:
        print("Failed:", url, e)

def scrape_pdf(url):
    try:
        response = requests.get(url, headers=HEADERS)
        with open("temp.pdf", "wb") as f:
            f.write(response.content)

        text = ""
        with pdfplumber.open("temp.pdf") as pdf:
            for page in pdf.pages:
                t = page.extract_text()
                if t:
                    text += t + " "
        return text
    except:
        return ""

# =========================
# LOAD / SCRAPE
# =========================
if args.use_corpus and os.path.exists("corpus.txt"):
    print("Loading corpus.txt...")
    with open("corpus.txt") as f:
        for line in f:
            tokens = line.strip().split()
            if tokens:
                all_sentences.append(tokens)
else:
    print("Scraping...")
    for link in web_links:
        scrape_and_process(link)

    for link in pdf_links:
        all_sentences.extend(preprocess(scrape_pdf(link)))

    print("\nSaving corpus to corpus.txt...")
    with open("corpus.txt", "w") as f:
        for sent in all_sentences:
            f.write(" ".join(sent) + "\n")

# =========================
# DATASET STATISTICS
# =========================
print("\n--- DATASET STATISTICS ---")

num_docs = len(all_sentences)
all_words = [w for s in all_sentences for w in s]
num_tokens = len(all_words)
vocab = set(all_words)
vocab_size = len(vocab)

print(f"Total Documents (sentences): {num_docs}")
print(f"Total Tokens: {num_tokens}")
print(f"Vocabulary Size: {vocab_size}")

# =========================
# WORD CLOUD
# =========================
all_words = [w for s in all_sentences for w in s]

wc = WordCloud(width=800, height=400).generate(" ".join(all_words))
plt.imshow(wc)
plt.axis("off")
plt.title("WordCloud")
plt.show()

# =========================
# CLEAN DATA
# =========================
word_counts = Counter(all_words)

filtered = []
for s in all_sentences:
    temp = [w for w in s if word_counts[w] >= MIN_FREQ]
    if len(temp) > 4:
        filtered.append(temp)

# =========================
# PHRASES
# =========================
phrases = Phrases(filtered, min_count=5, threshold=10)
bigram = Phraser(phrases)
sentences = [bigram[s] for s in filtered]

# =========================
# BASE MODELS
# =========================
print("\nTraining CBOW...")
cbow = Word2Vec(sentences, vector_size=200, window=5, sg=0, min_count=3, epochs=30)

print("Training Skip-Gram...")
skip = Word2Vec(sentences, vector_size=200, window=5, sg=1, min_count=3, epochs=30, negative=10)

# =========================
# EVALUATION FUNCTION
# =========================
def evaluate_model(model, words):
    scores = []
    for w in words:
        if w not in model.wv:
            continue
        sims = model.wv.most_similar(w, topn=5)
        avg_sim = np.mean([s for _, s in sims])
        scores.append(avg_sim)
    return np.mean(scores) if scores else 0

# =========================
# EXPERIMENT RUNNER
# =========================
def run_experiments(sentences):
    results = []

    for vec in EXPERIMENTS["vector_sizes"]:
        for win in EXPERIMENTS["window_sizes"]:
            for neg in EXPERIMENTS["negative_samples"]:

                print(f"\nRunning: dim={vec}, window={win}, neg={neg}")

                cbow = Word2Vec(sentences, vector_size=vec, window=win, sg=0, negative=neg, min_count=3, epochs=20)
                skip = Word2Vec(sentences, vector_size=vec, window=win, sg=1, negative=neg, min_count=3, epochs=20)

                cbow_score = evaluate_model(cbow, TARGET_WORDS)
                skip_score = evaluate_model(skip, TARGET_WORDS)

                results.append({
                    "dim": vec,
                    "window": win,
                    "neg": neg,
                    "cbow_score": cbow_score,
                    "skip_score": skip_score
                })

                print(f"CBOW: {cbow_score:.4f} | Skip: {skip_score:.4f}")

    return results

# =========================
# PRINT RESULTS
# =========================
def print_results(results):
    print("\n===== FINAL RESULTS =====\n")
    for r in results:
        print(
            f"Dim={r['dim']:3d} | Window={r['window']:2d} | Neg={r['neg']:2d} "
            f"| CBOW={r['cbow_score']:.4f} | Skip={r['skip_score']:.4f}"
        )

# =========================
# RUN EXPERIMENTS
# =========================
print("\n--- RUNNING EXPERIMENTS ---")
results = run_experiments(sentences)
print_results(results)

best = max(results, key=lambda x: x["skip_score"])
print("\nBEST CONFIG (Skip-Gram):", best)



# =========================
# NEIGHBOR COMPARISON
# =========================
def compare_neighbors(word):
    print(f"\n===== {word.upper()} =====")

    for name, model in [("CBOW", cbow), ("Skip-Gram", skip)]:
        if word not in model.wv:
            print(f"{name}: not found")
            continue

        print(f"\n{name}:")
        for w, s in model.wv.most_similar(word, topn=5):
            print(f"{w:20s} {s:.4f}")

print("\n--- NEAREST NEIGHBORS ---")
for w in ["research", "student", "phd", "exam"]:
    compare_neighbors(w)

# =========================
# ANALOGY COMPARISON
# =========================
def compare_analogy(a, b, c):
    print(f"\n {a} : {b} :: {c} : ?")

    for name, model in [("CBOW", cbow), ("Skip-Gram", skip)]:
        if not all(w in model.wv for w in [a, b, c]):
            print(f"{name}: missing words")
            continue

        print(f"\n{name}:")
        results = model.wv.most_similar(
            positive=[b, c],
            negative=[a],
            topn=5
        )

        for w, s in results:
            print(f"{w:20s} {s:.4f}")

print("\n--- ANALOGIES ---")
compare_analogy("phd", "research", "btech")
compare_analogy("student", "study", "faculty")
compare_analogy("research", "lab", "project")
compare_analogy("course", "semester", "program")

# =========================
# VISUALIZATION
# =========================
def visualize(model, title):
    words = [w for w in model.wv.index_to_key if len(w) > 4 and "_" not in w][:60]
    vectors = np.array([model.wv[w] for w in words])

    tsne = TSNE(n_components=2, perplexity=10, random_state=42)
    coords = tsne.fit_transform(vectors)

    plt.figure(figsize=(10, 8))
    plt.scatter(coords[:, 0], coords[:, 1])

    for i, word in enumerate(words):
        plt.annotate(word, (coords[i][0], coords[i][1]), fontsize=9)

    plt.title(title)
    plt.grid(True)
    plt.show()

print("\n--- VISUALIZATION ---")
visualize(cbow, "CBOW Embeddings")
visualize(skip, "Skip-Gram Embeddings")