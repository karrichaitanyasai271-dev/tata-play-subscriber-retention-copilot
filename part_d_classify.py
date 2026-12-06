"""Classify tickets with weak, strong zero-shot and few-shot prompts."""
import os
import pandas as pd
import mock_llm
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from llm_client import call_llm

os.makedirs("outputs", exist_ok=True)
LABELS = ["billing", "signal", "plan_change", "cancellation"]


def run_llm(prompt_value):
    """Turn the prompt into messages and call the model."""
    messages = []
    for m in prompt_value.to_messages():
        role = "system" if m.type == "system" else "user"
        messages.append({"role": role, "content": m.content})
    return call_llm(messages)


def make_chain(template):
    """Build prompt | function | StrOutputParser()."""
    return template | run_llm | StrOutputParser()


def main():
    tickets = pd.read_csv("data/raw/tickets.csv")
    tickets = tickets[tickets["text"].astype(str).str.strip() != "..."]
    print(f"readable tickets: {len(tickets)}")
    few = pd.read_csv("data/raw/few_shot_examples.csv")
    examples = "\n".join(
        f"Ticket: {row.text}\nLabel: {row.label}" for row in few.itertuples()
    )

    weak = ChatPromptTemplate.from_messages([
        ("system", "TICKET CLASSIFIER\nClassify this ticket."),
        ("human", "{ticket}"),
    ])
    strong = ChatPromptTemplate.from_messages([
        ("system", "TICKET CLASSIFIER\nClassify the ticket into one of billing, signal, plan_change, cancellation. Reply with only the label, nothing else."),
        ("human", "{ticket}"),
    ])
    few_shot = ChatPromptTemplate.from_messages([
        ("system", "TICKET CLASSIFIER\nClassify the ticket into one of billing, signal, plan_change, cancellation. Reply with only the label, nothing else.\n\nExamples:\n" + examples),
        ("human", "{ticket}"),
    ])

    for name, template in [("weak", weak), ("zero_shot", strong), ("few_shot", few_shot)]:
        mock_llm.reset()
        chain = make_chain(template)
        before = mock_llm._state["calls"]
        correct = 0
        valid = 0
        preds = {}
        for row in tickets.itertuples():
            reply = chain.invoke({"ticket": row.text}).strip()
            preds[row.ticket_id] = reply
            if reply in LABELS:
                valid += 1
                if reply == row.true_category:
                    correct += 1
        total = mock_llm._state["calls"] - before
        print(f"{name}: valid {valid}/{len(tickets)}, correct {correct}/{len(tickets)}, "
              f"rate limits recovered {total - len(tickets)}")
        if name == "zero_shot":
            rows_zero = preds
        elif name == "few_shot":
            rows_few = preds

    out = pd.DataFrame({
        "ticket_id": tickets["ticket_id"].values,
        "true_category": tickets["true_category"].values,
        "zero_shot": [rows_zero[tid] for tid in tickets["ticket_id"]],
        "few_shot": [rows_few[tid] for tid in tickets["ticket_id"]],
    })
    out.to_csv("outputs/ticket_classification.csv", index=False)
    print(f"saved: outputs/ticket_classification.csv, {len(out)} rows")


if __name__ == "__main__":
    main()