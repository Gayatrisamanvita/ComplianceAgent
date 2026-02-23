# 🛡️ Meta-Compliance Audit Agent

A sophisticated multi-agent AI system for automated compliance auditing across multiple regulatory frameworks including HIPAA, GDPR, OSHA, PCI-DSS, ISO 27001, and NIST CSF.

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)
![NVIDIA](https://img.shields.io/badge/NVIDIA-LLM%20API-green.svg)

## ✨ Features

- **Multi-Framework Support**: HIPAA, GDPR, OSHA, PCI-DSS, ISO 27001, NIST CSF
- **Intelligent Routing**: LLM + keyword/regex hybrid routing to detect applicable frameworks
- **Specialized Agents**: Dedicated compliance agents for each framework
- **Quality Control**: Controller and Judge agents for report validation
- **RAG Integration**: Knowledge base with compliance regulations
- **Web Search**: DuckDuckGo integration for latest updates
- **Beautiful Reports**: Color-coded PDF reports with professional formatting
- **Violation Highlighting**: Annotated PDFs with highlighted violations (plagiarism-checker style)
- **Premium UI**: Dark-themed Streamlit interface with gradient accents

## 🏗️ Architecture

```
Input Files (PDF/CSV)
        ↓
┌─────────────────┐
│  Input Parser   │  → Extracts text, tables, positions
└─────────────────┘
        ↓
┌─────────────────┐
│  Router Agent   │  → Detects applicable frameworks
└─────────────────┘
        ↓
┌─────────────────────────────────────────┐
│         Compliance Agents               │
│  ┌────┐ ┌────┐ ┌────┐ ┌────┐ ┌───┐ ┌───┐│
│  │HIPAA│ │GDPR│ │OSHA│ │PCI │ │ISO│ │NIST│
│  └────┘ └────┘ └────┘ └────┘ └───┘ └───┘│
└─────────────────────────────────────────┘
        ↓
┌─────────────────┐
│ Controller Agent│  → Quality validation
└─────────────────┘
        ↓
┌─────────────────┐
│  Judge Agent    │  → Final approval
└─────────────────┘
        ↓
┌─────────────────────────────────────────┐
│           Report Generation             │
│  • Consolidated PDF Report              │
│  • Annotated PDFs with highlights       │
└─────────────────────────────────────────┘
```

## 🚀 Quick Start

### Prerequisites

- Python 3.9+
- NVIDIA API Key (for LLM access)

### Installation

1. **Clone/Download the project**
   ```bash
   cd compliance-audit-agent
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   venv\Scripts\activate  # Windows
   # or
   source venv/bin/activate  # Linux/Mac
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment**
   ```bash
   cp .env.example .env
   # Edit .env and add your NVIDIA_API_KEY
   ```

5. **Run the application**
   ```bash
   streamlit run app.py
   ```

6. **Open browser**
   Navigate to `http://localhost:8501`

## 📖 Usage

1. **Add API Key**: Enter your NVIDIA API key in the sidebar
2. **Select Frameworks**: Choose which compliance frameworks to check
3. **Upload Documents**: Drag and drop PDF or CSV files
4. **Run Audit**: Click "Run Compliance Audit"
5. **Review Results**: View violations, scores, and recommendations
6. **Download Reports**: Get PDF reports and annotated documents

## 📁 Project Structure

```
compliance-audit-agent/
├── app.py                     # Streamlit main application
├── config.py                  # Configuration settings
├── requirements.txt           # Python dependencies
├── .env.example              # Environment template
│
├── agents/                    # Agent implementations
│   ├── base_agent.py         # Base agent with NVIDIA LLM
│   ├── input_parser.py       # PDF/CSV parsing
│   ├── router_agent.py       # Framework routing
│   ├── controller_agent.py   # Quality control
│   ├── judge_agent.py        # Final validation
│   └── compliance/           # Compliance-specific agents
│       ├── hipaa_agent.py
│       ├── gdpr_agent.py
│       ├── osha_agent.py
│       ├── pci_dss_agent.py
│       ├── iso_agent.py
│       └── nist_agent.py
│
├── rag/                       # RAG components
│   ├── knowledge_base.py     # ChromaDB vector store
│   └── web_search.py         # DuckDuckGo search
│
├── reports/                   # Report generation
│   ├── pdf_generator.py      # Consolidated PDF reports
│   ├── annotated_pdf.py      # Violation highlighting
│   └── styles.py             # Color schemes
│
├── knowledge/                 # Compliance knowledge base
│   ├── hipaa/
│   ├── gdpr/
│   ├── osha/
│   ├── pci_dss/
│   ├── iso/
│   └── nist/
│
├── sample_data/               # Test files
│   ├── sample_patient_records.csv
│   └── sample_payment_records.csv
│
└── output/                    # Generated reports
```

## 🎨 Report Features

### Consolidated Report
- **Validation Summary**: Overall score with color coding
- **Executive Summary**: High-level findings
- **Violations Table**: All violations with severity colors
- **Framework Details**: Per-framework analysis
- **Recommendations**: Prioritized remediation steps

### Annotated PDFs
- **Highlight Violations**: Color-coded by severity
- **Comment Annotations**: Detailed violation info
- **Legend**: Severity color guide
- **Hyperlinks**: Links to detailed findings

### Color Scheme
| Status/Severity | Color |
|-----------------|-------|
| Pass/Low | 🟢 Green |
| Warning/Medium | 🟡 Yellow |
| High | 🟠 Orange |
| Fail/Critical | 🔴 Red |

## 🔧 Configuration

Edit `config.py` or `.env` to customize:

```python
# Model settings
MODEL_NAME = "meta/llama-3.1-70b-instruct"
LLM_CONFIG = {
    "temperature": 0.3,
    "top_p": 0.7,
    "max_tokens": 4096,
}

# Add custom keywords for routing
COMPLIANCE_KEYWORDS = {
    "HIPAA": ["hipaa", "phi", "patient", ...],
    ...
}
```

## 📚 Adding Knowledge

Add compliance documents to the `knowledge/` directory:

```
knowledge/
├── hipaa/
│   ├── hipaa_regulations.txt
│   └── hipaa_examples.pdf
├── gdpr/
│   └── gdpr_regulations.txt
...
```

The RAG system will automatically index new documents.

## 🛠️ Extending

### Add New Compliance Framework

1. Create agent in `agents/compliance/`:
   ```python
   from .base_compliance import BaseComplianceAgent
   
   class NewFrameworkAgent(BaseComplianceAgent):
       FRAMEWORK_NAME = "NEW"
       ...
   ```

2. Register in `agents/compliance/__init__.py`

3. Add keywords to `config.py`

4. Add knowledge documents to `knowledge/new/`

## 📝 License

MIT License - See LICENSE file

## 🤝 Contributing

Contributions welcome! Please read CONTRIBUTING.md first.

## ⚠️ Disclaimer

This tool is for informational purposes only and does not constitute legal advice. Always consult qualified compliance professionals for official audits.
