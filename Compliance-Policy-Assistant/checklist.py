
import pandas as pd
from pathlib import Path

# --------------------------------------------------
# FILE CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
CHECKLIST_FILE = BASE_DIR / "checklist_data.csv"

ALLOWED_STATUSES = [
    "Not Started",
    "In Progress",
    "Completed"
]


# --------------------------------------------------
# LOAD CHECKLIST DATA
# --------------------------------------------------

def load_checklist():

    if not CHECKLIST_FILE.exists():
        raise FileNotFoundError(
            f"Checklist file not found: {CHECKLIST_FILE}"
        )

    df = pd.read_csv(CHECKLIST_FILE)

    required_columns = [
        "item_id",
        "checklist_item",
        "owner",
        "due_date",
        "status",
        "source_policy_id"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    df["due_date"] = pd.to_datetime(
        df["due_date"],
        errors="coerce"
    )

    df["status"] = df["status"].fillna("Not Started")

    return df


checklist_df = load_checklist()


# --------------------------------------------------
# SAVE CHECKLIST
# --------------------------------------------------

def save_checklist():

    checklist_df.to_csv(
        CHECKLIST_FILE,
        index=False,
        date_format="%Y-%m-%d"
    )


# --------------------------------------------------
# REFRESH TASK STATUS
# --------------------------------------------------

def refresh_task_status():

    today = pd.Timestamp.today().normalize()

    checklist_df["task_status"] = "Upcoming"

    overdue_mask = (
        (checklist_df["due_date"] < today)
        & (checklist_df["status"] != "Completed")
        & checklist_df["due_date"].notna()
    )

    checklist_df.loc[
        overdue_mask,
        "task_status"
    ] = "Overdue"

    checklist_df.loc[
        checklist_df["status"] == "Completed",
        "task_status"
    ] = "Completed"

    return checklist_df


# --------------------------------------------------
# DISPLAY CHECKLIST
# --------------------------------------------------

def show_checklist():

    refresh_task_status()

    display_columns = [
        "item_id",
        "checklist_item",
        "owner",
        "due_date",
        "status",
        "task_status"
    ]

    print("\nCOMPLIANCE CHECKLIST")
    print("=" * 70)

    print(
        checklist_df[display_columns].to_string(
            index=False
        )
    )


# --------------------------------------------------
# CHECKLIST SUMMARY
# --------------------------------------------------

def checklist_summary():

    refresh_task_status()

    total = len(checklist_df)

    completed = (
        checklist_df["status"] == "Completed"
    ).sum()

    in_progress = (
        checklist_df["status"] == "In Progress"
    ).sum()

    not_started = (
        checklist_df["status"] == "Not Started"
    ).sum()

    overdue = (
        checklist_df["task_status"] == "Overdue"
    ).sum()

    completion = (
        (completed / total) * 100
        if total > 0 else 0
    )

    return {
        "total": int(total),
        "completed": int(completed),
        "in_progress": int(in_progress),
        "not_started": int(not_started),
        "overdue": int(overdue),
        "completion_percentage": round(
            completion, 2
        )
    }


# --------------------------------------------------
# UPDATE TASK STATUS
# --------------------------------------------------

def update_task_status(item_id, new_status):

    if new_status not in ALLOWED_STATUSES:
        raise ValueError(
            f"Invalid status: {new_status}"
        )

    matching = checklist_df["item_id"] == item_id

    if not matching.any():
        raise ValueError(
            f"Task ID not found: {item_id}"
        )

    checklist_df.loc[
        matching,
        "status"
    ] = new_status

    refresh_task_status()
    save_checklist()

    return True


# --------------------------------------------------
# GENERATE REMINDER
# --------------------------------------------------

def generate_reminder(item_id):

    matching = checklist_df[
        checklist_df["item_id"] == item_id
    ]

    if matching.empty:
        return None

    task = matching.iloc[0]

    due_date = (
        task["due_date"].strftime("%d-%m-%Y")
        if pd.notna(task["due_date"])
        else "Not specified"
    )

    reminder = f"""
Subject: Compliance Task Reminder - {item_id}

Hello {task['owner']},

This is a reminder regarding the following
compliance checklist item:

Task ID: {item_id}
Task: {task['checklist_item']}
Due Date: {due_date}
Current Status: {task['status']}

Please review this task and update its status
once the required action is completed.

Regards,
Compliance Team
"""

    return reminder


# --------------------------------------------------
# UPCOMING TASKS
# --------------------------------------------------

def show_upcoming_tasks(days=7):

    refresh_task_status()

    today = pd.Timestamp.today().normalize()
    end_date = today + pd.Timedelta(days=days)

    upcoming = checklist_df[
        (checklist_df["due_date"] >= today)
        & (checklist_df["due_date"] <= end_date)
        & (checklist_df["status"] != "Completed")
    ]

    return upcoming


# --------------------------------------------------
# OVERDUE ESCALATION
# --------------------------------------------------

def generate_overdue_escalation():

    refresh_task_status()

    overdue_tasks = checklist_df[
        checklist_df["task_status"] == "Overdue"
    ]

    if overdue_tasks.empty:

        return (
            "No overdue tasks found. "
            "No escalation is needed."
        )

    task_details = []

    for _, task in overdue_tasks.iterrows():

        due_date = (
            task["due_date"].strftime("%d-%m-%Y")
            if pd.notna(task["due_date"])
            else "Not specified"
        )

        task_details.append(
            f"- {task['item_id']}: "
            f"{task['checklist_item']} | "
            f"Owner: {task['owner']} | "
            f"Due Date: {due_date}"
        )

    escalation = f"""
Subject: Escalation - Overdue Compliance Tasks

Hello Compliance Manager,

The following compliance checklist tasks
are currently overdue:

{chr(10).join(task_details)}

Please review these pending items and
coordinate with the respective owners.

Regards,
Compliance Team
"""

    return escalation


# --------------------------------------------------
# INITIAL TEST
# --------------------------------------------------

if __name__ == "__main__":

    print("Compliance Checklist Tracker")
    print("=" * 50)

    show_checklist()

    print("\nCHECKLIST SUMMARY")
    print(checklist_summary())

    print("\nUPCOMING TASKS")
    print(show_upcoming_tasks(days=7))

    print("\nOVERDUE ESCALATION")
    print(generate_overdue_escalation())
