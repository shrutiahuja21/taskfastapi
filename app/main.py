import os
from typing import TypedDict, List, Dict
from fastapi import FastAPI, UploadFile, File, Form
from pypdf import PdfReader
from dotenv import load_dotenv

from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

app = FastAPI()
print("DEBUG: Loading correct Claim Processing Pipeline with InvalidUpdateError fix...")

llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)

# -----------------------------
# 1. STATE
# -----------------------------

class ClaimState(TypedDict):
    claim_id: str
    pages: List[str]
    classified_pages: Dict[str, List[str]]
    id_data: dict
    discharge_data: dict
    bill_data: dict
    final_output: dict


# -----------------------------
# 2. SEGREGATOR NODE
# -----------------------------

def segregator_node(state: ClaimState):

    classification_prompt = ChatPromptTemplate.from_template("""
You are a document classification agent.

Classify the page into ONE of the categories:

- claim_forms
- cheque_or_bank_details
- identity_document
- itemized_bill
- discharge_summary
- prescription
- investigation_report
- cash_receipt
- other

Return ONLY the category name.

Page:
{page}
""")

    classified = {}

    for page in state["pages"]:
        prompt = classification_prompt.format_messages(page=page)
        response = llm.invoke(prompt)
        category = response.content.strip()

        if category not in classified:
            classified[category] = []

        classified[category].append(page)

    return {"classified_pages": classified}


# -----------------------------
# 3. ID AGENT
# -----------------------------

def id_agent_node(state: ClaimState):

    relevant_pages = (
        state["classified_pages"].get("identity_document", []) +
        state["classified_pages"].get("claim_forms", [])
    )

    if not relevant_pages:
        return {"id_data": {}}

    text = "\n\n".join(relevant_pages)

    prompt = ChatPromptTemplate.from_template("""
Extract identity & insurance details.

Return JSON with:
- patient_name
- date_of_birth
- id_number
- policy_number
- contact_number
- email
- address

Text:
{text}
""")

    response = llm.invoke(prompt.format_messages(text=text))
    return {"id_data": response.content}


# -----------------------------
# 4. DISCHARGE SUMMARY AGENT
# -----------------------------

def discharge_agent_node(state: ClaimState):

    pages = state["classified_pages"].get("discharge_summary", [])

    if not pages:
        return {"discharge_data": {}}

    text = "\n\n".join(pages)

    prompt = ChatPromptTemplate.from_template("""
Extract discharge summary details.

Return JSON with:
- admission_date
- discharge_date
- diagnosis
- attending_physician
- hospital_name
- length_of_stay
- discharge_condition

Text:
{text}
""")

    response = llm.invoke(prompt.format_messages(text=text))
    return {"discharge_data": response.content}


# -----------------------------
# 5. ITEMIZED BILL AGENT
# -----------------------------

def bill_agent_node(state: ClaimState):

    pages = state["classified_pages"].get("itemized_bill", [])

    if not pages:
        return {"bill_data": {}}

    text = "\n\n".join(pages)

    prompt = ChatPromptTemplate.from_template("""
Extract itemized billing details.

Return JSON with:
- bill_number
- bill_date
- items (description, qty, rate, amount)
- subtotal
- tax
- total_amount

Verify totals mathematically.

Text:
{text}
""")

    response = llm.invoke(prompt.format_messages(text=text))
    return {"bill_data": response.content}


# -----------------------------
# 6. AGGREGATOR
# -----------------------------

def aggregator_node(state: ClaimState):

    final_output = {
        "claim_id": state["claim_id"],
        "identity_details": state["id_data"],
        "discharge_summary": state["discharge_data"],
        "itemized_bill": state["bill_data"]
    }

    return {"final_output": final_output}


# -----------------------------
# 7. LANGGRAPH BUILD
# -----------------------------

builder = StateGraph(ClaimState)

builder.add_node("segregator", segregator_node)
builder.add_node("id_agent", id_agent_node)
builder.add_node("discharge_agent", discharge_agent_node)
builder.add_node("bill_agent", bill_agent_node)
builder.add_node("aggregator", aggregator_node)

builder.set_entry_point("segregator")

builder.add_edge("segregator", "id_agent")
builder.add_edge("segregator", "discharge_agent")
builder.add_edge("segregator", "bill_agent")

builder.add_edge("id_agent", "aggregator")
builder.add_edge("discharge_agent", "aggregator")
builder.add_edge("bill_agent", "aggregator")

builder.add_edge("aggregator", END)

graph = builder.compile()


# -----------------------------
# 8. FASTAPI ENDPOINT
# -----------------------------

@app.post("/api/process")
async def process_claim(
    claim_id: str = Form(...),
    file: UploadFile = File(...)
):

    pdf = PdfReader(file.file)
    pages = [page.extract_text() for page in pdf.pages]

    initial_state = {
        "claim_id": claim_id,
        "pages": pages,
        "classified_pages": {},
        "id_data": {},
        "discharge_data": {},
        "bill_data": {},
        "final_output": {}
    }

    result = graph.invoke(initial_state)

    return result["final_output"]

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=9000)
