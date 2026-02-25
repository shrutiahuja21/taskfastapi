from typing import TypedDict, Dict, List, Optional
from pydantic import BaseModel

class ClaimState(TypedDict):
    claim_id: str
    pages: List[str]
    classified_pages: Dict[str, List[str]]
    id_data: dict
    discharge_data: dict
    bill_data: dict
    final_output: dict

class IdentityDetails(BaseModel):
    patient_name: str
    date_of_birth: str
    id_number: str
    policy_number: str
    contact_number: Optional[str]
    email: Optional[str]
    address: str

class DischargeSummary(BaseModel):
    admission_date: str
    discharge_date: str
    diagnosis: str
    attending_physician: str
    hospital_name: str
    length_of_stay: str
    discharge_condition: str

class BillItem(BaseModel):
    description: str
    quantity: str
    rate: str
    amount: str

class ItemizedBill(BaseModel):
    bill_number: str
    bill_date: str
    items: List[BillItem]
    subtotal: float
    tax: float
    total_amount: float
