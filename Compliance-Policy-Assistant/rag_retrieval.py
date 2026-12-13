
import json
import re
from pathlib import Path


# --------------------------------------------------
# LOAD POLICY CHUNKS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
METADATA_PATH = BASE_DIR / "vectorstore" / "chunks_metadata.json"

with open(METADATA_PATH, "r", encoding="utf-8") as file:
    policy_chunks = json.load(file)


# --------------------------------------------------
# STOPWORDS
# --------------------------------------------------

STOPWORDS = {
    "what", "is", "the", "a", "an", "are",
    "of", "to", "in", "for", "and", "or",
    "does", "do", "how", "when", "where",
    "who", "which", "with", "on", "by",
    "be", "can", "could", "should", "would",
    "about", "tell", "me", "please", "policy",
    "must", "may", "will", "shall"
}


# --------------------------------------------------
# POLICY TOPIC MAPPING
# --------------------------------------------------

POLICY_TOPICS = {

    "01_Employee_Data_Privacy_Policy.pdf": {
        "privacy", "personal", "information",
        "employee", "employees", "data",
        "collect", "collection", "processing",
        "records", "record", "inventory",
        "payroll", "attendance", "contact",
        "emergency", "retention", "sharing",
        "disclosure", "review"
    },

    "02_Information_Security_Policy.pdf": {
        "security", "incident", "phishing",
        "malware", "unauthorized", "unauthorised",
        "access", "breach", "threat",
        "report", "reporting", "protection",
        "systems", "information"
    },

    "03_Password_Access_Control_Policy.pdf": {
        "password", "passwords", "authentication",
        "credentials", "login", "access",
        "account", "accounts", "multi",
        "factor", "manager", "reuse"
    },

    "04_Employee_Code_of_Conduct.pdf": {
        "conduct", "behaviour", "behavior",
        "ethics", "professional", "workplace",
        "employee", "employees", "misconduct",
        "responsibility", "discipline"
    },

    "05_Data_Backup_Recovery_Policy.pdf": {
        "backup", "backups", "recovery",
        "restore", "restoration", "data",
        "disaster", "continuity", "storage",
        "recover", "retention"
    }
}


# --------------------------------------------------
# QUERY EXPANSION
# --------------------------------------------------

SYNONYMS = {

    "personal": {
        "personal", "employee", "individual",
        "private", "personally"
    },

    "information": {
        "information", "data", "details",
        "records"
    },

    "collect": {
        "collect", "collected", "collection",
        "gather", "obtain", "capture"
    },

    "employees": {
        "employee", "employees", "staff",
        "workers", "personnel"
    },

    "review": {
        "review", "reviewed", "reviewing",
        "check", "checked", "assess"
    },

    "password": {
        "password", "passwords", "credentials",
        "login"
    },

    "incident": {
        "incident", "event", "breach",
        "threat", "attack"
    },

    "report": {
        "report", "reported", "reporting",
        "notify", "notified"
    },

    "backup": {
        "backup", "backups", "copy",
        "copies", "restore"
    },

    "recovery": {
        "recovery", "recover", "restore",
        "restoration"
    }
}


# --------------------------------------------------
# TOKENIZATION
# --------------------------------------------------

def tokenize(text):

    words = set(
        re.findall(r"\b[a-zA-Z0-9]+\b", text.lower())
    )

    return words - STOPWORDS


def expand_query(question):

    original_words = tokenize(question)
    expanded_words = set(original_words)

    for word in original_words:

        if word in SYNONYMS:
            expanded_words.update(SYNONYMS[word])

    return original_words, expanded_words


# --------------------------------------------------
# IDENTIFY RELEVANT POLICY DOCUMENTS
# --------------------------------------------------

def identify_policy_sources(question):

    original_words, expanded_words = expand_query(question)

    source_scores = {}

    for source, topic_words in POLICY_TOPICS.items():

        matches = expanded_words.intersection(topic_words)

        score = len(matches)

        exact_matches = original_words.intersection(topic_words)

        score += len(exact_matches) * 1.5

        source_scores[source] = score

    sorted_sources = sorted(
        source_scores.items(),
        key=lambda item: item[1],
        reverse=True
    )

    if not sorted_sources or sorted_sources[0][1] == 0:
        return set()

    best_score = sorted_sources[0][1]

    return {
        source
        for source, score in sorted_sources
        if score >= max(1, best_score * 0.60)
    }


# --------------------------------------------------
# RETRIEVE RELEVANT POLICY CHUNKS
# --------------------------------------------------

def retrieve_policy_context(question, top_k=5):

    original_words, expanded_words = expand_query(question)

    if not expanded_words:
        return []

    matching_sources = identify_policy_sources(question)

    results = []

    for chunk in policy_chunks:

        source = chunk["source"]

        # IMPORTANT: Restrict retrieval to matching policies
        if matching_sources and source not in matching_sources:
            continue

        chunk_words = tokenize(chunk["text"])

        common_words = expanded_words.intersection(chunk_words)
        exact_matches = original_words.intersection(chunk_words)

        if not common_words:
            continue

        body_score = len(common_words) / max(len(expanded_words), 1)

        exact_score = len(exact_matches) / max(len(original_words), 1)

        source_bonus = 0.30 if source in matching_sources else 0.0

        final_score = (
            (0.60 * body_score)
            + (0.40 * exact_score)
            + source_bonus
        )

        results.append({
            "source": source,
            "chunk_id": chunk["chunk_id"],
            "text": chunk["text"],
            "score": round(final_score, 4)
        })

    results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return results[:top_k]


# --------------------------------------------------
# BUILD CONTEXT AND CITATIONS
# --------------------------------------------------

def build_context_with_citations(question, top_k=5):

    results = retrieve_policy_context(
        question,
        top_k=top_k
    )

    context_parts = []
    citations = []

    for result in results:

        source = result["source"]
        chunk_id = result["chunk_id"]
        text = result["text"]

        context_parts.append(
            f"[Source: {source} | Chunk: {chunk_id}]\n{text}"
        )

        citations.append({
            "source": source,
            "chunk_id": chunk_id
        })

    return "\n\n".join(context_parts), citations


# --------------------------------------------------
# TEST RETRIEVAL
# --------------------------------------------------

if __name__ == "__main__":

    print("Policy chunks loaded:", len(policy_chunks))

    test_questions = [
        "What personal information may the company collect from employees?",
        "Who maintains the employee data processing inventory?",
        "How often must employee personal data processing records be reviewed?",
        "What are the password requirements?",
        "How should employees report a security incident?",
        "What behaviour is expected from employees under the code of conduct?",
        "What is the purpose of the data backup policy?"
    ]

    for question in test_questions:

        print("\n" + "=" * 65)
        print("QUESTION:", question)

        results = retrieve_policy_context(question, top_k=5)

        if not results:
            print("No matching chunks found.")
            continue

        for result in results:

            print(
                "\nSource:", result["source"],
                "| Chunk:", result["chunk_id"],
                "| Score:", result["score"]
            )

            print("Text:", result["text"][:250])
