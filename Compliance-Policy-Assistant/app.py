
import streamlit as st
import pandas as pd
from pathlib import Path

from answer_generator import generate_answer

from checklist import (
    checklist_df,
    refresh_task_status,
    update_task_status,
    generate_reminder,
    generate_overdue_escalation,
    checklist_summary
)


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Compliance Policy Assistant",
    page_icon="🛡️",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.title("🛡️ Compliance Policy Assistant")

st.caption(
    "Policy Question Answering | Compliance Checklist | Reminders"
)


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Module",
    [
        "Policy Q&A",
        "Checklist Dashboard",
        "Reminder Generator",
        "Evaluation Results"
    ]
)


# --------------------------------------------------
# POLICY Q&A
# --------------------------------------------------

if page == "Policy Q&A":

    st.header("📚 Ask Your Policy Documents")

    st.write(
        "Ask a question about the sample compliance policies."
    )

    question = st.text_area(
        "Enter your question",
        placeholder="Example: What are the password requirements?"
    )

    if st.button("Get Answer", type="primary"):

        if not question.strip():

            st.warning("Please enter a question.")

        else:

            with st.spinner("Searching policy documents..."):

                try:

                    result = generate_answer(question)

                    st.subheader("Answer")
                    st.write(result["answer"])

                    st.subheader("Source Citations")

                    if result["citations"]:

                        for citation in result["citations"]:

                            st.info(
                                f"Source: {citation['source']} | "
                                f"Chunks: {citation['chunk_ids']}"
                            )

                    else:

                        st.warning("No source citations found.")

                except Exception as error:

                    st.error(
                        f"Unable to generate answer: {error}"
                    )

            st.caption(
                "Answers are extracted from synthetic sample policies. "
                "Verify important decisions against the source documents."
            )


# --------------------------------------------------
# CHECKLIST DASHBOARD
# --------------------------------------------------

elif page == "Checklist Dashboard":

    st.header("✅ Compliance Checklist Dashboard")

    refresh_task_status()

    summary = checklist_summary()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Tasks",
        summary["total"]
    )

    col2.metric(
        "Completed",
        summary["completed"]
    )

    col3.metric(
        "In Progress",
        summary["in_progress"]
    )

    col4.metric(
        "Overdue",
        summary["overdue"]
    )

    st.progress(
        summary["completion_percentage"] / 100
    )

    st.write(
        f"Completion: {summary['completion_percentage']}%"
    )

    st.subheader("All Checklist Tasks")

    display_columns = [
        "item_id",
        "checklist_item",
        "owner",
        "due_date",
        "status",
        "task_status"
    ]

    st.dataframe(
        checklist_df[display_columns],
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Update Task Status")

    task_ids = checklist_df["item_id"].tolist()

    selected_id = st.selectbox(
        "Select Task ID",
        task_ids
    )

    selected_status = st.selectbox(
        "New Status",
        [
            "Not Started",
            "In Progress",
            "Completed"
        ]
    )

    if st.button("Update Task", type="primary"):

        try:

            update_task_status(
                selected_id,
                selected_status
            )

            st.success(
                f"{selected_id} updated successfully."
            )

            st.rerun()

        except Exception as error:

            st.error(
                f"Unable to update task: {error}"
            )


# --------------------------------------------------
# REMINDER GENERATOR
# --------------------------------------------------

elif page == "Reminder Generator":

    st.header("📩 Compliance Reminder Generator")

    task_ids = checklist_df["item_id"].tolist()

    selected_id = st.selectbox(
        "Select Task",
        task_ids
    )

    if st.button("Generate Reminder", type="primary"):

        try:

            reminder = generate_reminder(selected_id)

            if reminder:

                st.subheader("Reminder Draft")

                st.text_area(
                    "Reminder Draft",
                    value=reminder,
                    height=300
                )

            else:

                st.error("Unable to generate reminder.")

        except Exception as error:

            st.error(
                f"Unable to generate reminder: {error}"
            )

    st.divider()

    st.subheader("⚠️ Overdue Escalation")

    st.write(
        "Generate an escalation email for overdue compliance tasks."
    )

    if st.button("Generate Escalation Draft"):

        try:

            escalation = generate_overdue_escalation()

            # Handle the None response safely

            if escalation is None:

                st.success(
                    "No overdue tasks. No escalation is needed."
                )

            else:

                st.success(
                    "Escalation draft generated successfully."
                )

                st.text_area(
                    "Escalation Email Draft",
                    value=escalation,
                    height=350
                )

        except Exception as error:

            st.error(
                f"Unable to generate escalation: {error}"
            )


# --------------------------------------------------
# EVALUATION RESULTS
# --------------------------------------------------

elif page == "Evaluation Results":

    st.header("📊 RAG Evaluation Results")

    evaluation_file = (
        BASE_DIR / "evaluation_results.csv"
    )

    if evaluation_file.exists():

        try:

            evaluation_df = pd.read_csv(
                evaluation_file
            )

            st.write(
                "Evaluation results from the saved test dataset."
            )

            st.dataframe(
                evaluation_df,
                use_container_width=True,
                hide_index=True
            )

            total_questions = len(evaluation_df)

            st.metric(
                "Total Test Questions",
                total_questions
            )

            if (
                "correct" in evaluation_df.columns
                and total_questions > 0
            ):

                correct_count = (
                    evaluation_df["correct"]
                    .astype(str)
                    .str.lower()
                    .isin(["true", "1"])
                    .sum()
                )

                accuracy = (
                    correct_count / total_questions * 100
                )

                st.metric(
                    "Answerability Classification Accuracy",
                    f"{accuracy:.1f}%"
                )

                st.caption(
                    "This metric evaluates answerability classification "
                    "on the saved test set. It does not establish "
                    "overall answer or citation accuracy."
                )

        except Exception as error:

            st.error(
                f"Unable to load evaluation results: {error}"
            )

    else:

        st.warning(
            "evaluation_results.csv was not found."
        )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Prototype | Synthetic sample compliance documents | "
    "Not legal advice or evidence of actual company compliance."
)
