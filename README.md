# AI Document Processing Agent

A sophisticated multi-agent Streamlit application for intelligent document classification and data extraction using LangGraph orchestration.

## Features

- **Multi-Agent Architecture**: Uses LangGraph to orchestrate specialized agents:
  - **Classification Agent**: Identifies document type and data elements
  - **Prompt Generation Agent**: Creates optimized extraction prompts
  - **Extraction Agent**: Runs prompts across multiple AI models in parallel
  - **Scorer Agent**: Evaluates results and selects best model for each field

- **Multi-Model Extraction**: Leverages three leading AI models:
  - OpenAI GPT-5
  - Anthropic Claude Sonnet 4
  - Google Gemini 2.5 Pro

- **Interactive UI**:
  - Left panel: Chatbot interface for document upload
  - Right panel: Results display with model selection
  - Top progress bar: Real-time workflow status

- **Ground Truth Refinement**: Provide correct values to improve prompt accuracy and re-process documents

## Architecture

```
User uploads document
    ↓
Classification Agent (GPT-5)
    ↓ (identifies doctype & data elements)
Prompt Generation Agent (GPT-5)
    ↓ (creates extraction prompts)
Extraction Agent (Parallel execution)
    ├─ GPT-5
    ├─ Claude Sonnet 4
    └─ Gemini 2.5 Pro
    ↓ (all model results)
Scorer Agent (GPT-5)
    ↓ (evaluates & selects best)
Results Display
```

## Setup

### Prerequisites

You need API keys for the following services:
- OpenAI API Key
- Anthropic API Key
- Google Gemini API Key

### API Keys Configuration

Set up your API keys in the Replit Secrets panel:
- `OPENAI_API_KEY`
- `ANTHROPIC_API_KEY`
- `GEMINI_API_KEY`

## Usage

1. **Upload Document**: Click the file uploader to upload a PDF, PNG, or JPG document
2. **Process**: Click "Process Document" to start the multi-agent workflow
3. **View Results**: See extracted data with the best model selected for each field
4. **Refine (Optional)**: If results need improvement, click "Provide Ground Truth" to input correct values
5. **Re-process**: The system will refine prompts and re-run extraction with improved accuracy

## Supported Document Types

The system automatically detects and processes various document types:
- Invoices
- Receipts
- ID Cards
- Bank Statements
- Forms
- And more...

## Technology Stack

- **Framework**: Streamlit
- **Orchestration**: LangGraph
- **AI Models**: OpenAI GPT-5, Anthropic Claude, Google Gemini
- **Document Processing**: PyPDF2, pdf2image, Pillow
- **Language**: Python 3.11

## Project Structure

```
.
├── app.py                 # Main Streamlit application
├── workflow.py            # LangGraph workflow orchestration
├── agents.py              # Agent implementations
├── model_clients.py       # AI model client wrappers
├── .streamlit/
│   └── config.toml       # Streamlit configuration
└── README.md             # This file
```

## How It Works

1. **Classification**: The document image is analyzed to determine its type (invoice, receipt, etc.) and identify relevant data fields to extract.

2. **Prompt Generation**: For each identified field, an optimized extraction prompt is generated based on the document type and field characteristics.

3. **Multi-Model Extraction**: Each prompt is executed against three different AI models in parallel, generating multiple candidate extractions.

4. **Scoring & Selection**: An AI-powered scorer evaluates all candidate extractions and selects the best result for each field based on consistency, formatting, and reasonableness.

5. **Ground Truth Refinement**: Users can provide correct values for fields, which triggers prompt refinement and re-processing for improved accuracy.

## Features in Detail

### Progress Tracking
Real-time status bar shows:
- ✅ Classification
- ✅ Prompt Generation
- ✅ Extraction
- ✅ Scoring
- ✅ Results

### Results Display
For each extracted field:
- Field name
- Best model selected
- Extracted value
- Confidence score
- All model results comparison
- Prompt used for extraction

### Ground Truth Form
- Field name
- Current extracted value
- Input for correct value
- Automatic prompt refinement
- One-click re-processing

## License

This project is built on Replit and uses various AI services subject to their respective terms of service.
