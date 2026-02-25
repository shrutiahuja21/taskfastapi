import os
import json
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from .models import ClaimState

# Initialize LLM
llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash")

SEGREGATOR_PROMPT = """
You are a document classification agent.

Classify the given page into ONE of the following categories:
- claim_forms
- cheque_or_bank_details
- identity_document
- itemized_bill
- discharge_summary
- prescription
- investigation_report
- cash_receipt
- other

Return only the category name.

Page Content:
{page_text}
"""

ID_AGENT_PROMPT = """
Extract identity and insurance details from the provided text.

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
"""

DISCHARGE_AGENT_PROMPT = """
Extract discharge summary details from the provided text.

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
"""

BILL_AGENT_PROMPT = """
Extract itemized bill details from the provided text.

Return JSON with:
- bill_number
- bill_date
- items (list of {description, quantity, rate, amount})
- subtotal
- tax
- total_amount

Also verify that the subtotal + tax equals the total_amount.

Text:
{text}
"""

def segregator_node(state: ClaimState):
    pages = state["pages"]
    classified_pages = {
        "claim_forms": [],
        "cheque_or_bank_details": [],
        "identity_document": [],
        "itemized_bill": [],
        "discharge_summary": [],
        "prescription": [],
        "investigation_report": [],
        "cash_receipt": [],
        "other": []
    }
    
    prompt = ChatPromptTemplate.from_template(SEGREGATOR_PROMPT)
    chain = prompt | llm
    
    for page_text in pages:
        response = chain.invoke({"page_text": page_text})
        category = response.content.strip().lower()
        if category in classified_pages:
            classified_pages[category].append(page_text)
        else:
            classified_pages["other"].append(page_text)
            
    return {"classified_pages": classified_pages}

def id_agent_node(state: ClaimState):
    # Processes: identity_document, claim_forms (if identity info present)
    relevant_pages = state["classified_pages"].get("identity_document", []) + \
                     state["classified_pages"].get("claim_forms", [])
    
    if not relevant_pages:
        return {"id_data": {}}
        
    combined_text = "\n---\n".join(relevant_pages)
    prompt = ChatPromptTemplate.from_template(ID_AGENT_PROMPT)
    chain = prompt | llm
    
    response = chain.invoke({"text": combined_text})
    try:
        # Simple JSON extraction from response
        content = response.content.strip()
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0].strip()
        data = json.loads(content)
        return {"id_data": data}
    except Exception:
        return {"id_data": {"error": "Failed to parse JSON"}}

def discharge_agent_node(state: ClaimState):
    relevant_pages = state["classified_pages"].get("discharge_summary", [])
    
    if not relevant_pages:
        return {"discharge_data": {}}
        
    combined_text = "\n---\n".join(relevant_pages)
    prompt = ChatPromptTemplate.from_template(DISCHARGE_AGENT_PROMPT)
    chain = prompt | llm
    
    response = chain.invoke({"text": combined_text})
    try:
        content = response.content.strip()
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0].strip()
        data = json.loads(content)
        return {"discharge_data": data}
    except Exception:
        return {"discharge_data": {"error": "Failed to parse JSON"}}

def bill_agent_node(state: ClaimState):
    relevant_pages = state["classified_pages"].get("itemized_bill", [])
    
    if not relevant_pages:
        return {"bill_data": {}}
    combined_text = "\n---\n".join(relevant_pages)
    prompt = ChatPromptTemplate.from_template(BILL_AGENT_PROMPT)
    chain = prompt | llm
    
    response = chain.invoke({"text": combined_text})
    try:
        content = response.content.strip()
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0].strip()
        data = json.loads(content)
        return {"bill_data": data}
    except Exception:
        return {"bill_data": {"error": "Failed to parse JSON"}}

def aggregator_node(state: ClaimState):
    final_output = {
        "claim_id": state["claim_id"],
        "identity_details": state["id_data"],
        "discharge_summary": state["discharge_data"],
        "itemized_bill": state["bill_data"]
    }
    return {"final_output": final_output}
