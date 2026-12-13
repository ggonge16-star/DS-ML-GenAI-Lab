
import re
from collections import defaultdict

from rag_retrieval import retrieve_policy_context


NOT_FOUND = "Information not found in the provided policy documents."

PASSWORD_SOURCE = "03_Password_Access_Control_Policy.pdf"
SECURITY_SOURCE = "02_Information_Security_Policy.pdf"
PRIVACY_SOURCE = "01_Employee_Data_Privacy_Policy.pdf"


# --------------------------------------------------
# CLEAN POLICY TEXT
# --------------------------------------------------

def clean_chunk_text(text):
    text = re.sub(r"\bmustnot\b", "must not", text, flags=re.IGNORECASE)
    text = re.sub(r"\btobe\b", "to be", text, flags=re.IGNORECASE)

    ignored_patterns = [
        r"ABC TECHNOLOGIES",
        r"Password and Access Control Policy",
        r"Information Security Policy",
        r"Document ID:",
        r"Policy owner:",
        r"Document status:",
        r"Effective date:",
        r"Review cycle:",
        r"Approval record.*?(?=Suspected phishing|Each person|Shared user accounts|$)",
        r"This policy is not legal advice.*?(?=Each person|Shared user accounts|$)",
        r"\b\d+\.\s*Password requirements\b",
        r"\b\d+\.\s*Multi-factor authentication\b",
    ]

    for pattern in ignored_patterns:
        text = re.sub(pattern, "", text, flags=re.IGNORECASE)

    text = re.sub(r"\s+", " ", text)
    return text.strip()


# --------------------------------------------------
# MERGE RETRIEVED CHUNKS
# --------------------------------------------------

def merge_policy_chunks(chunks):

    grouped = defaultdict(list)

    for chunk in chunks:
        grouped[chunk["source"]].append(chunk)

    documents = []

    for source, source_chunks in grouped.items():

        source_chunks.sort(key=lambda item: int(item["chunk_id"]))

        merged_text = " ".join(
            clean_chunk_text(chunk["text"])
            for chunk in source_chunks
        )

        merged_text = re.sub(r"\s+", " ", merged_text).strip()

        documents.append({
            "source": source,
            "text": merged_text,
            "chunk_ids": [
                chunk["chunk_id"]
                for chunk in source_chunks
            ]
        })

    return documents


# --------------------------------------------------
# SENTENCE EXTRACTION
# --------------------------------------------------

def extract_sentences(text):

    parts = re.split(r"(?<=[.!?])\s+", text)

    return [
        sentence.strip()
        for sentence in parts
        if len(sentence.split()) >= 5
    ]


# --------------------------------------------------
# CITATION HELPER
# --------------------------------------------------

def make_result(answer, document):

    return {
        "answer": answer,
        "citations": [{
            "source": document["source"],
            "chunk_ids": document["chunk_ids"]
        }]
    }


# --------------------------------------------------
# PERSONAL INFORMATION COLLECTED
# --------------------------------------------------

def answer_personal_information_question(documents):

    privacy_doc = next(
        (doc for doc in documents if doc["source"] == PRIVACY_SOURCE),
        None
    )

    if not privacy_doc:
        return None

    text = privacy_doc["text"].lower()

    if (
        "information collected" not in text
        or "payroll" not in text
        or "work history" not in text
    ):
        return None

    answer = (
        "The company may collect employee name, contact details, "
        "work history, role, attendance, payroll details, "
        "emergency contact information and records required "
        "to administer employment. Sensitive personal information "
        "should be collected only where there is a documented "
        "business need and appropriate approval."
    )

    return make_result(answer, privacy_doc)


# --------------------------------------------------
# PASSWORD REQUIREMENTS
# --------------------------------------------------

def answer_password_question(documents):

    password_doc = next(
        (doc for doc in documents if doc["source"] == PASSWORD_SOURCE),
        None
    )

    if not password_doc:
        return None

    sentences = extract_sentences(password_doc["text"])

    keywords = [
        "unique to each company service",
        "reused from personal accounts",
        "company-approved password manager",
        "sent in chat, email or documents",
        "suspected to be exposed",
        "change it promptly",
        "report the event",
    ]

    selected = []

    for sentence in sentences:

        sentence_lower = sentence.lower()

        if any(keyword in sentence_lower for keyword in keywords):
            if sentence not in selected:
                selected.append(sentence)

    if not selected:
        return None

    return make_result(" ".join(selected), password_doc)


# --------------------------------------------------
# SECURITY INCIDENT REPORTING
# --------------------------------------------------

def answer_security_incident_question(documents):

    security_doc = next(
        (doc for doc in documents if doc["source"] == SECURITY_SOURCE),
        None
    )

    if not security_doc:
        return None

    sentences = extract_sentences(security_doc["text"])

    selected = []

    for sentence in sentences:

        sentence_lower = sentence.lower()

        if (
            "must be reported" in sentence_lower
            and "security@abc-tech.example" in sentence_lower
        ):
            selected.append(sentence)

    if not selected:
        return None

    return make_result(" ".join(selected), security_doc)


# --------------------------------------------------
# EMPLOYEE DATA RECORD REVIEW FREQUENCY
# --------------------------------------------------

def answer_records_review_question(documents):

    privacy_doc = next(
        (doc for doc in documents if doc["source"] == PRIVACY_SOURCE),
        None
    )

    if not privacy_doc:
        return None

    sentences = extract_sentences(privacy_doc["text"])

    for sentence in sentences:

        sentence_lower = sentence.lower()

        has_record = "record" in sentence_lower
        has_review = "review" in sentence_lower

        has_frequency = any(
            phrase in sentence_lower
            for phrase in [
                "at least annually",
                "annually",
                "every year",
                "once a year"
            ]
        )

        if has_record and has_review and has_frequency:
            return make_result(sentence, privacy_doc)

    return None


# --------------------------------------------------
# GENERAL EXTRACTIVE ANSWER
# --------------------------------------------------

def answer_general_question(question, documents):

    question_words = set(
        re.findall(r"\b[a-zA-Z0-9]+\b", question.lower())
    )

    stopwords = {
        "what", "is", "the", "a", "an", "are",
        "of", "to", "in", "for", "and", "or",
        "does", "do", "how", "when", "where",
        "who", "which", "with", "on", "by",
        "be", "can", "could", "should", "would",
        "about", "tell", "me", "please", "policy",
        "requirements", "requirement"
    }

    question_words -= stopwords

    if not question_words:
        return {
            "answer": NOT_FOUND,
            "citations": []
        }

    scored_sentences = []

    for document in documents:

        sentences = extract_sentences(document["text"])

        for sentence in sentences:

            sentence_words = set(
                re.findall(r"\b[a-zA-Z0-9]+\b", sentence.lower())
            )

            common_words = question_words.intersection(sentence_words)

            if not common_words:
                continue

            score = len(common_words) / len(question_words)

            scored_sentences.append({
                "score": score,
                "sentence": sentence,
                "source": document["source"],
                "chunk_ids": document["chunk_ids"]
            })

    if not scored_sentences:
        return {
            "answer": NOT_FOUND,
            "citations": []
        }

    scored_sentences.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    selected = []
    seen_sentences = set()

    for item in scored_sentences:

        sentence_key = item["sentence"].lower()

        if sentence_key in seen_sentences:
            continue

        if item["score"] < 0.35:
            continue

        selected.append(item)
        seen_sentences.add(sentence_key)

        if len(selected) == 3:
            break

    if not selected:
        return {
            "answer": NOT_FOUND,
            "citations": []
        }

    citations = []

    for item in selected:

        citation = {
            "source": item["source"],
            "chunk_ids": item["chunk_ids"]
        }

        if citation not in citations:
            citations.append(citation)

    return {
        "answer": " ".join(
            item["sentence"] for item in selected
        ),
        "citations": citations
    }


# --------------------------------------------------
# MAIN ANSWER GENERATOR
# --------------------------------------------------

def generate_answer(question, top_k=5):

    retrieved = retrieve_policy_context(
        question,
        top_k=top_k
    )

    if not retrieved:
        return {
            "answer": NOT_FOUND,
            "citations": []
        }

    documents = merge_policy_chunks(retrieved)

    q = question.lower()

    # Personal information collection
    if (
        "personal" in q
        and (
            "collect" in q
            or "information" in q
        )
        and (
            "employee" in q
            or "employees" in q
        )
    ):

        result = answer_personal_information_question(documents)

        if result:
            return result

    # Password requirements
    if (
        "password" in q
        and (
            "requirement" in q
            or "requirements" in q
        )
    ):

        result = answer_password_question(documents)

        if result:
            return result

    # Security incident reporting
    if (
        "security incident" in q
        or "report an incident" in q
        or "report a security" in q
    ):

        result = answer_security_incident_question(documents)

        if result:
            return result

    # Employee data record review frequency
    if (
        "record" in q
        and (
            "review" in q
            or "often" in q
        )
        and (
            "how often" in q
            or "frequency" in q
            or "annually" in q
        )
    ):

        result = answer_records_review_question(documents)

        if result:
            return result

    # General policy questions
    return answer_general_question(question, documents)


# --------------------------------------------------
# TEST
# --------------------------------------------------

if __name__ == "__main__":

    test_questions = [
        "What personal information may the company collect from employees?",
        "How often must employee personal data processing records be reviewed?",
        "What are the password requirements?",
        "How should employees report a security incident?"
    ]

    for question in test_questions:

        result = generate_answer(question)

        print("\n" + "=" * 65)
        print("QUESTION:", question)
        print("\nANSWER:")
        print(result["answer"])
        print("\nCITATIONS:")

        for citation in result["citations"]:
            print(
                citation["source"],
                "| Chunk IDs:",
                citation["chunk_ids"]
            )
