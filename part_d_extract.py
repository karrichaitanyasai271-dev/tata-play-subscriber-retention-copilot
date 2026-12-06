"""Extract ticket fields with Pydantic, retrying on validation errors."""
import json
import os
import pandas as pd
import mock_llm
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from typing import Literal, Optional

from llm_client import call_llm

os.makedirs("outputs", exist_ok=True)


class TicketRecord(BaseModel):
    """One extracted ticket record."""
    subscriber_id: Optional[str] = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


def run_llm(prompt_value):
    """Turn the prompt into messages and call the model."""
    messages = []
    for m in prompt_value.to_messages():
        role = "system" if m.type == "system" else "user"
        messages.append({"role": role, "content": m.content})
    return call_llm(messages)


def hand_demos():
    """Show how Pydantic checks the fields, by hand."""
    rec = TicketRecord(subscriber_id=None, category="billing", urgency="3", wants_refund=False)
    print(f'"3" -> urgency {rec.urgency} ({type(rec.urgency).__name__})')
    for label, kwargs in [
        ("urgency=9", {"subscriber_id": None, "category": "billing", "urgency": 9, "wants_refund": False}),
        ('category="refund"', {"subscriber_id": None, "category": "refund", "urgency": 3, "wants_refund": False}),
    ]:
        try:
            TicketRecord(**kwargs)
            print(f"{label}: no error")
        except Exception as e:
            print(f"{label}: {type(e).__name__}")
            for err in e.errors():
                print(f"  field {err['loc'][0]}, error type {err['type']}")


def extract_one(ticket_text, parser):
    """Extract one ticket, retrying up to 2 times on a bad reply."""
    # escape braces in the format instructions so LangChain does not read them as variables
    instructions = parser.get_format_instructions().replace("{", "{{").replace("}", "}}")
    template = ChatPromptTemplate.from_messages([
        ("system", "TICKET EXTRACTOR\n" + instructions),
        ("human", "{ticket}"),
    ])
    prompt_value = template.invoke({"ticket": ticket_text})
    messages = []
    for m in prompt_value.to_messages():
        role = "system" if m.type == "system" else "user"
        messages.append({"role": role, "content": m.content})
    reply = call_llm(messages)
    n_calls = 1
    for attempt in range(3):
        try:
            return parser.parse(reply), attempt, n_calls
        except Exception as e:
            if attempt == 2:
                return None, attempt, n_calls
            messages.append({"role": "assistant", "content": reply})
            messages.append({"role": "user", "content": f"VALIDATION ERROR: {e}"})
            reply = call_llm(messages)
            n_calls += 1
    return None, 2, n_calls


def main():
    hand_demos()
    parser = PydanticOutputParser(pydantic_object=TicketRecord)
    tickets = pd.read_csv("data/raw/tickets.csv")
    mock_llm.reset()
    before = mock_llm._state["calls"]
    first_ok = 0
    retry_ok = 0
    manual = 0
    llm_calls = 0
    records = []
    for row in tickets.itertuples():
        rec, attempt, n_calls = extract_one(row.text, parser)
        llm_calls += n_calls
        if rec is None:
            manual += 1
            records.append({"ticket_id": row.ticket_id, "status": "manual_review", "record": None})
        else:
            if attempt == 0:
                first_ok += 1
            else:
                retry_ok += 1
            records.append({"ticket_id": row.ticket_id, "status": "valid", "record": rec.model_dump()})
    total = mock_llm._state["calls"] - before
    print(f"\nvalid first time: {first_ok}, valid after retry: {retry_ok}, manual_review: {manual}")
    print(f"rate limits recovered: {total - llm_calls}")
    valid_recs = [r["record"] for r in records if r["record"] is not None]
    print(f"valid records: {len(valid_recs)}, wants_refund true: {sum(r['wants_refund'] for r in valid_recs)}, "
          f"null subscriber_id: {sum(r['subscriber_id'] is None for r in valid_recs)}")
    with open("outputs/ticket_extractions.jsonl", "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    print(f"saved: outputs/ticket_extractions.jsonl, {len(records)} lines")


if __name__ == "__main__":
    main()