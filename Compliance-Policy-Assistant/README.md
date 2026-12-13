# 🛡️ Compliance Policy Assistant

**Policy Question Answering | Compliance Checklist | Reminders**

A Python and Streamlit-based prototype that helps users explore sample compliance policies, track compliance tasks, and generate reminder and escalation drafts.

## 📌 Project Overview

The Compliance Policy Assistant is designed to make sample compliance documents easier to understand and manage.

Users can ask questions about policy documents, view source citations, monitor checklist tasks, and prepare reminder messages for pending or overdue tasks.

This project was developed as part of the Rishabh iTech Internship Program 2026 assessment.

## ✨ Features

### 1. Policy Question Answering
- Ask questions about the available policy documents.
- Retrieve relevant policy information.
- Display answers with source document names and chunk references.
- Show an information-not-found response when the documents do not support an answer.

### 2. Compliance Checklist Dashboard
- View all 20 checklist tasks.
- Track completed, in-progress, and not-started tasks.
- Monitor overdue tasks.
- Update task statuses.
- View overall completion percentage.

### 3. Reminder Generator
- Prepare reminders for compliance tasks.
- Include task details, owner, and due date.
- Generate escalation drafts for overdue tasks.

### 4. Evaluation Results
- View the prepared test-question evaluation results.
- Review answerability classification performance.

## 🧰 Technology Stack

- Python
- Streamlit
- Pandas
- PDF policy documents
- Keyword-based policy retrieval
- Extractive answer generation
- CSV-based checklist management

## 📂 Project Structure

```text
Compliance_Policy_Assistant/
│
├── app.py
├── rag_retrieval.py
├── answer_generator.py
├── checklist.py
├── checklist_data.csv
├── evaluation_results.csv
│
├── vectorstore/
│   ├── chunks_metadata.json
│   └── policy_faiss.index
│
└── README.md
```

The sample dataset is maintained separately in the `Compliance_Policy_Assistant_Dataset` folder.

## ⚙️ Installation and Setup

### Prerequisites
- Python 3
- Visual Studio Code
- pip

### Step 1: Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Open the project folder

```bash
cd Compliance_Policy_Assistant
```

### Step 3: Install dependencies

```bash
pip install streamlit pandas
```

### Step 4: Run the application

```bash
python -m streamlit run app.py
```

The application will open in your browser.

## 🧪 Evaluation

The prototype includes a prepared test set of 20 questions.

The current evaluation reports 100% answerability classification on this test set. This metric measures whether questions are classified as answerable or not answerable. It does not represent overall factual accuracy or citation accuracy.

## ⚠️ Current Limitations

- Policy retrieval currently uses keyword matching rather than live semantic vector search.
- Answer generation uses extractive and rule-based logic, not a generative LLM.
- The sample policies and checklist are synthetic.
- The prototype is not a legal compliance tool.

## 🔮 Future Improvements

- Improve retrieval relevance and citation precision.
- Add support for uploading new policy documents.
- Integrate a suitable generative language model.
- Add persistent database storage.
- Improve automated reminders and escalation workflows.
- Expand evaluation with factual and citation-quality metrics.

## 🔒 Disclaimer

This project uses synthetic sample compliance documents created for demonstration and assessment purposes.

It does not provide legal advice, certify regulatory compliance, or establish that any real organization is compliant.

## 👨‍💻 Author

**Ganesh Gonge**

GitHub: https://github.com/ggonge16-star

AI/ML | Generative AI | Python | NLP | RAG