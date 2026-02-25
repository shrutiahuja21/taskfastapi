# Claim Processing Pipeline

This project implements an automated insurance claim processing pipeline using FastAPI and LangGraph. It leverages Large Language Models (LLMs) to classify document pages and extract structured information from identity documents, discharge summaries, and itemized bills.

## Architecture

The pipeline follows a multi-agent workflow:

1.  **Segregator Agent**: Takes the full PDF (split into pages) and classifies each page into one of 9 types (claim forms, identity document, discharge summary, itemized bill, etc.).
2.  **Extraction Agents**:
    *   **ID Agent**: Processes identity-related pages.
    *   **Discharge Summary Agent**: Processes medical discharge summaries.
    *   **Itemized Bill Agent**: Processes billing information and verifies calculations.
3.  **Aggregator**: Combines results from all extraction agents into a final JSON response.

### Workflow Diagram

```text
START
   ↓
Segregator Agent (AI)
   ↓
 ┌───────────────┬───────────────────────┬───────────────────────┐
 ↓               ↓                       ↓
ID Agent     Discharge Summary Agent   Itemized Bill Agent
   └───────────────┬───────────────────────┬───────────────────────┘
                   ↓
               Aggregator
                   ↓
                  END
```

## Features

- **Page-level Routing**: Only relevant pages are sent to specific extraction agents, optimizing LLM usage.
- **Structured Extraction**: Converts raw OCR/text into clean JSON models.
- **Scalable Design**: Built with LangGraph for robust state management and parallel execution.

## Getting Started

### Prerequisites

- Python 3.9+
- OpenAI API Key

### Installation

1.  Clone the repository:
    ```bash
    git clone <repository-url>
    cd claim-processing-pipeline
    ```

2.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

3.  Configure environment variables:
    Create a `.env` file in the root directory:
    ```env
    OPENAI_API_KEY=your_api_key_here
    ```

### Running the Application

Start the FastAPI server:

```bash
uvicorn main:app --reload
```

The API will be available at `http://localhost:9000`.

## API Usage

### Process a Claim

**Endpoint**: `POST /api/process`

**Parameters**:
- `claim_id` (Form Data): Unique identifier for the claim.
- `file` (File): The claim document (PDF).

**Example Request (curl)**:

```bash
curl -X 'POST' \
  'http://localhost:9000/api/process' \
  -H 'accept: application/json' \
  -H 'Content-Type: multipart/form-data' \
  -F 'claim_id=CLM-2024-789456' \
  -F 'file=@final.pdf;type=application/pdf'
```

### Sample Response

```json
{
  "claim_id": "CLM-2024-789456",
  "identity_details": {
    "patient_name": "John Michael Smith",
    "date_of_birth": "March 15, 1985",
    "id_number": "ID-987-654-321",
    "policy_number": "POL-987654321",
    "contact_number": "+1-555-0123",
    "email": "john.smith@email.com",
    "address": "456 Oak Street, Apt 12B, Springfield, IL 62701"
  },
  "discharge_summary": {
    "admission_date": "January 20, 2025",
    "discharge_date": "January 25, 2025",
    "diagnosis": "Community Acquired Pneumonia (CAP)",
    "attending_physician": "Dr. Sarah Johnson, MD",
    "hospital_name": "City Medical Center",
    "length_of_stay": "5 days",
    "discharge_condition": "Stable, improved"
  },
  "itemized_bill": {
    "bill_number": "BILL-2025-789456",
    "bill_date": "February 1, 2025",
    "subtotal": 6113.0,
    "tax": 305.65,
    "total_amount": 6418.65
  }
}
```
