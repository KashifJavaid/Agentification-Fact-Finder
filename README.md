# 🔎 Agentification Fact Finder

A multi-agent research system that handles complex questions using specialized AI agents working together. Built with OpenAI Agents SDK.

## 🎯 What This System Does

Breaks down complex topics, searches multiple sources in parallel, checks source quality, detects conflicts, and synthesizes findings into professional reports with proper citations.

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- At least one AI provider API key

### Installation
```bash
git clone <repository-url>
cd deep_research_system
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Configuration
Create `.env` with your API keys:
```env
# AI Providers (choose one)
OPENAI_API_KEY=your_openai_key
# OR
AZURE_OPENAI_API_KEY=your_azure_key
AZURE_OPENAI_ENDPOINT=your_azure_endpoint

# Search Providers (optional; system gracefully falls back)
# Primary: Tavily, Alternate: SerpAPI (Google); fallback: DuckDuckGo
TAVILY_API_KEY=your_tavily_key
SEARCH_API_KEY=your_serpapi_key
```

> **⚠️ Provider Support**: Currently tested and optimized for **OpenAI and Azure OpenAI only**. Uses OpenAI Agents SDK for reliable structured output and function calling.

### Usage

#### CLI
```bash
python run.py --question "What are the benefits of electric cars?"
python run.py --list-models
```

#### Web UI (Recommended)
```bash
streamlit run src/apps/streamlit_app.py --server.port 8501
# Open http://localhost:8501
```

#### Desktop App
```bash
python src/apps/desktop_app_qt.py
```

### 🎥 Demo videos

[![Watch demo 1](https://img.youtube.com/vi/1h03Uun6zOU/hqdefault.jpg)](https://www.youtube.com/watch?v=1h03Uun6zOU)

[![Watch demo 2](https://img.youtube.com/vi/AxdfEggx_OE/hqdefault.jpg)](https://www.youtube.com/watch?v=AxdfEggx_OE)

## 🧪 Testing

```bash
pytest tests/ -v
```

## 📦 System Architecture

### **Visual Overview**

```
                    🔍 USER INPUT: "Research Question"
                              │
                              ▼
                    ┌─────────────────────────┐
                    │   🎯 QUERY CLASSIFIER   │
                    │   (Complexity Level)    │
                    └─────────────────────────┘
                              │
                              ▼
            ┌─────────────────────────────────────────────────────────┐
            │                RESEARCH PIPELINE                        │
            │                                                         │
            │  Level 1: 5 sources  │ Level 2: 8 sources              │
            │  Level 3: 12 sources │ Level 4: 20 sources + Analytics │
            └─────────────────────────────────────────────────────────┘
                              │
                              ▼
    ┌─────────────────────────────────────────────────────────────────────┐
    │                    🧠 STRATEGIC THINKING                           │
    │  • Identifies domain experts    • Finds key studies               │
    │  • Maps data sources           • Develops search strategy         │
    └─────────────────────────────────────────────────────────────────────┘
                              │
                              ▼
    ┌─────────────────────────────────────────────────────────────────────┐
    │                     📋 PLANNING AGENT                              │
    │  Input: Complex Question  →  Output: Targeted Research Tasks       │
    │  "AI impact on healthcare"  →  [Task1, Task2, Task3, ...]         │
    └─────────────────────────────────────────────────────────────────────┘
                              │
                              ▼
    ┌─────────────────────────────────────────────────────────────────────┐
    │                    🔍 PARALLEL SEARCH                              │
    │                                                                     │
    │  ┌─────────┐    ┌─────────┐    ┌─────────┐    ┌─────────┐         │
    │  │ Task 1  │    │ Task 2  │    │ Task 3  │    │ Task N  │         │
    │  │ 🌐      │    │ 🌐      │    │ 🌐      │    │ 🌐      │         │
    │  │ Tavily  │    │ Tavily  │    │ Tavily  │    │ Tavily  │         │
    │  │ + DDG   │    │ + DDG   │    │ + DDG   │    │ + DDG   │         │
    │  └─────────┘    └─────────┘    └─────────┘    └─────────┘         │
    └─────────────────────────────────────────────────────────────────────┘
                              │
                              ▼
    ┌─────────────────────────────────────────────────────────────────────┐
    │                   📊 ANALYSIS PIPELINE                             │
    │                                                                     │
    │  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐                │
    │  │ 🏅 QUALITY  │  │ ⚔️ CONFLICTS │  │ 📋 EVIDENCE │                │
    │  │ ASSESSOR    │  │ DETECTOR    │  │ EXTRACTOR   │                │
    │  │             │  │             │  │             │                │
    │  │ Rates all   │  │ Finds       │  │ Structures  │                │
    │  │ sources     │  │ disagreements│  │ key data    │                │
    │  │ H/M/L       │  │ between srcs │  │ into tables │                │
    │  └─────────────┘  └─────────────┘  └─────────────┘                │
    └─────────────────────────────────────────────────────────────────────┘
                              │
                              ▼
    ┌─────────────────────────────────────────────────────────────────────┐
    │                  🧠 ADVANCED ANALYSIS                              │
    │                                                                     │
    │  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐                │
    │  │ 🔗 SYNTHESIS│  │ 📈 ANALYTICS│  │ 🎯 REASONING │                │
    │  │ AGENT       │  │ AGENT       │  │ AGENT        │                │
    │  │             │  │             │  │              │                │
    │  │ Combines    │  │ Statistical │  │ Causal       │                │
    │  │ findings    │  │ analysis &  │  │ analysis &   │                │
    │  │ with logic  │  │ trends      │  │ implications │                │
    │  └─────────────┘  └─────────────┘  └─────────────┘                │
    └─────────────────────────────────────────────────────────────────────┘
                              │
                              ▼
    ┌─────────────────────────────────────────────────────────────────────┐
    │                    📝 REPORT GENERATION                            │
    │                                                                     │
    │  Input: All Analysis Results  →  Output: Professional Report       │
    │                                                                     │
    │  • Executive Summary          • Evidence Tables                     │
    │  • Key Findings              • Statistical Analysis                │
    │  • Conflicts & Limitations   • Strategic Recommendations           │
    │  • Professional Citations    • Source Quality Assessment           │
    └─────────────────────────────────────────────────────────────────────┘
                              │
                              ▼
    ┌─────────────────────────────────────────────────────────────────────┐
    │                     📊 USER INTERFACES                             │
    │                                                                     │
    │  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐                │
    │  │ 🌐 WEB UI   │  │ 🖥️ DESKTOP  │  │ 💻 CLI      │                │
    │  │             │  │ APP         │  │             │                │
    │  │ Streamlit   │  │ Qt/PySide6  │  │ Command     │                │
    │  │ Interactive │  │ Native      │  │ Line        │                │
    │  │ Real-time   │  │ Offline     │  │ Automated   │                │
    │  │ Progress    │  │ Storage     │  │ Scripting   │                │
    │  └─────────────┘  └─────────────┘  └─────────────┘                │
    └─────────────────────────────────────────────────────────────────────┘
```

### **Key Features Flow**

```
🎯 COMPLEXITY LEVELS:
├── Level 1: Basic Research      (5 sources, 3 tasks, basic agents)
├── Level 2: Comparative         (8 sources, 4 tasks, + conflict detection)  
├── Level 3: Complex Investigation (12 sources, 6 tasks, + analytics)
└── Level 4: Expert Challenge    (20 sources, 8 tasks, + strategic thinking)

🤖 AGENT SPECIALIZATIONS:
├── Strategic Thinker → Domain expertise & search strategy
├── Planning Agent → Task decomposition & query generation
├── Fact Finder → Multi-source web search & data gathering
├── Quality Assessor → Source credibility rating (.gov, .edu, etc.)
├── Conflict Detector → Disagreement identification with citations
├── Evidence Extractor → Structured data tables & metrics
├── Analytics Agent → Statistical analysis & trend detection
├── Synthesis Agent → Logical combination with causal reasoning
├── Reasoning Agent → Strategic implications & recommendations
└── Report Writer → Professional formatted output with citations

🔗 DATA FLOW:
Question → Classification → Strategic Planning → Task Generation → 
Parallel Search → Quality Assessment → Conflict Detection → 
Evidence Extraction → Analytics → Synthesis → Reasoning → Report
```

## 📁 Project Structure

```
deep_research_system/
├── run.py              # Main entry point
├── src/
│   ├── agents/          # AI agent implementations
│   │   ├── research_agents.py
│   │   ├── synthesis_agent.py
│   │   ├── planning_agent.py
│   │   └── data_analytics_agent.py
│   ├── core/           # Core system logic
│   │   ├── deep_research_system.py
│   │   ├── settings.py
│   │   └── providers.py
│   ├── models/         # Data models and classifiers
│   │   ├── evidence.py
│   │   ├── citation_manager.py
│   │   └── query_classifier.py
│   ├── tools/          # Utility tools
│   │   ├── search_tools.py
│   │   └── quality.py
│   ├── writers/        # Report generation
│   │   ├── report_writer.py
│   │   └── adaptive_report_writer.py
│   └── apps/           # User interfaces
│       ├── streamlit_app.py
│       └── desktop_app_qt.py
├── tests/              # Test suite
├── requirements.txt    # Dependencies
├── README.md          # Documentation
├── TESTING.md         # Testing guide
└── test_complexity_system.py  # Complexity testing tool
```

## 📦 Deliverables

### **Core Components**

| Component | Description |
|-----------|------------|
| `src/core/deep_research_system.py` | **Main Lead Fact Finder Agent** - Coordinates the entire research workflow, manages agent handoffs, and orchestrates parallel processing |
| `src/agents/research_agents.py` | **Specialist Research Agents** - Fact-finder for web search, summarizer for synthesis, and writer for final output |
| `src/agents/planning_agent.py` | **Strategic Planning Agent** - Breaks complex questions into targeted research tasks with domain expertise and search strategies |
| `src/agents/synthesis_agent.py` | **Synthesis & Analysis Agents** - Advanced synthesis, conflict detection, evidence extraction, and analytical reasoning |
| `src/writers/report_writer.py` | **Professional Report Writer** - Creates structured research reports with citations, evidence tables, and executive summaries |
| `src/models/query_classifier.py` | **Query Complexity Classifier** - Automatically classifies questions into 4 complexity levels and adapts research approach |
| `src/writers/adaptive_report_writer.py` | **Level-Appropriate Report Writer** - Generates reports tailored to query complexity (basic to expert level) |
| `src/agents/data_analytics_agent.py` | **Data Analytics Agent** - Statistical analysis, trend detection, and quantitative insights from research findings |

### **Supporting Systems**

| Component | Purpose |
|-----------|---------|
| `src/tools/search_tools.py` | Multi-provider web search (Tavily → SerpAPI → DuckDuckGo fallback) with source quality |
| `src/models/citation_manager.py` | Professional citation formatting and reference management |
| `src/models/evidence.py` | Structured evidence extraction and tabulation |
| `src/tools/quality.py` | Source credibility rating system (.gov, .edu, industry rankings) |
| `src/core/providers.py` | Multi-model AI provider support (OpenAI, Azure OpenAI) |

### **User Interfaces**

| Interface | Features |
|-----------|----------|
| `src/apps/streamlit_app.py` | **Web UI** - Interactive research interface with real-time progress, complexity controls, and export options |
| `src/apps/desktop_app_qt.py` | **Desktop App** - Native Qt application with offline capabilities and local result storage |
| **CLI** | Command-line interface for automated research and scripting |

### **Key Features Implemented**

✅ **Complexity-Driven Research** - Automatic adaptation of research depth based on question complexity  
✅ **Multi-Agent Coordination** - Specialized agents working in parallel with intelligent handoffs  
✅ **Professional Citations** - Numbered references with complete bibliographies  
✅ **Conflict Detection** - Identifies disagreements between sources with specific citations  
✅ **Evidence Tables** - Structured data extraction with quality ratings  
✅ **Source Quality Assessment** - Automatic rating of all sources (High/Medium/Low)  
✅ **Statistical Analytics** - Quantitative analysis of research findings with trend detection  
✅ **Multi-Provider Support** - Works with OpenAI and Azure OpenAI models  
✅ **Comprehensive Testing** - 85% classification accuracy with 40+ sample questions  

### **Research Capabilities**

The system handles four complexity levels:

| Level | Approach | Sources | Features |
|-------|----------|---------|----------|
| **Level 1** | Basic Research | 5 sources, 3 tasks | Simple factual queries |
| **Level 2** | Comparative Analysis | 8 sources, 4 tasks | Multi-option comparisons |
| **Level 3** | Complex Investigation | 12 sources, 6 tasks | Temporal analysis + conflicts |
| **Level 4** | Expert Challenge | 20 sources, 8 tasks | Strategic analysis + analytics |

### **Example Research Questions**

**Basic (Level 1):** "What are the benefits of remote work?"  
**Comparative (Level 2):** "Compare TensorFlow vs PyTorch for deep learning"  
**Complex (Level 3):** "How has AI adoption in healthcare changed from 2020 to 2024?"  
**Expert (Level 4):** "Analyze the economic impact of remote work on SMBs vs large corporations including productivity data"

### **Agent Coordination Flow**

1. **Query Classifier** → Determines complexity level and research approach
2. **Strategic Thinker** → Identifies domain experts, key studies, and search strategies  
3. **Planning Agent** → Breaks question into targeted research tasks
4. **Fact Finder** → Executes parallel web searches across multiple sources
5. **Conflict Detector** → Identifies disagreements between sources
6. **Evidence Extractor** → Creates structured data tables with metrics
7. **Analytics Agent** → Performs statistical analysis and trend detection
8. **Synthesis Agent** → Combines findings with causal reasoning
9. **Report Writer** → Creates professional report with proper citations

Each agent is specialized for its role and communicates through structured handoffs, ensuring comprehensive coverage while maintaining efficiency and accuracy.
