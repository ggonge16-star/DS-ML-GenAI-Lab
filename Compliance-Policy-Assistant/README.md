<div align="center">

<img src="assets/logo.svg" alt="Compliance Policy Assistant logo" width="130">

# Compliance Policy Assistant

**Policy Q&A • Compliance Checklist • Reminders**

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data-150458?logo=pandas&logoColor=white)

[**🌐 Live Demo**](https://ds-ml-genai-lab-gy2zjta5vjvqjbxwpcnckf.streamlit.app) · [Features](#-features) · [Setup](#️-installation-and-setup) · [Limitations](#️-current-limitations)

</div>

---

## 📌 Overview

A Python and Streamlit prototype to explore sample compliance policies, track compliance tasks, and draft reminders and escalations. Developed for the **Rishabh iTech Internship Program 2026** assessment.

## ✨ Features

| Module | What it does |
|---|---|
| **Policy Q&A** | Keyword-based retrieval, answers with source document and chunk references, "information not found" for unsupported questions |
| **Checklist Dashboard** | 20 tasks, status updates, overdue monitoring, completion percentage |
| **Reminder Generator** | Reminders with task details, owner and due date; escalation email drafts for overdue tasks |
| **Evaluation Results** | Expected vs. predicted answerability labels on the test dataset |

## 🧰 Tech Stack

- Python, Streamlit, Pandas
- PDF policy documents and CSV-based checklist
- Keyword-based retrieval with extractive, rule-based answers

## 📂 Project Structure

```text
Compliance-Policy-Assistant/
├── app.py
├── rag_retrieval.py
├── answer_generator.py
├── checklist.py
├── checklist_data.csv
├── evaluation_results.csv
├── requirements.txt
├── README.md
├── .gitignore
├── assets/
│   └── logo.svg
└── vectorstore/
    ├── chunks_metadata.json
    └── policy_faiss.index
```

The synthetic sample dataset is kept separately in the `Compliance_Policy_Assistant_Dataset` folder.

## ⚙️ Installation and Setup

Requires Python 3, pip and Git.

```bash
git clone https://github.com/ggonge16-star/DS-ML-GenAI-Lab.git
cd DS-ML-GenAI-Lab/Compliance-Policy-Assistant
pip install -r requirements.txt
python -m streamlit run app.py
```

## 🧪 Evaluation

**100% answerability classification accuracy** on a prepared set of 20 questions.

> This measures only whether a question is classified as answerable or not. It does not represent factual accuracy, retrieval quality or citation accuracy.

## ⚠️ Current Limitations

- Retrieval uses keyword matching, not live semantic vector search.
- Answers are extractive and rule-based, not from a generative LLM.
- Evaluation is limited to 20 synthetic questions.
- Citations identify relevant chunks but may not be pinpoint accurate.
- Sample policies and checklist are synthetic.

## 🔮 Future Improvements

- Better retrieval relevance and citation precision
- Upload support for new policy documents
- Generative language model integration
- Persistent database storage
- Improved reminder and escalation workflows
- Factual accuracy and citation-quality metrics

## 🔒 Disclaimer

Built with synthetic documents for demonstration and assessment. It is not a legal compliance tool, does not give legal advice or certify compliance.

## 👨‍💻 Author

**Ganesh Gonge** · [GitHub](https://github.com/ggonge16-star) · [Portfolio Repository](https://github.com/ggonge16-star/DS-ML-GenAI-Lab)

**Python | Streamlit | NLP | Information Retrieval**
