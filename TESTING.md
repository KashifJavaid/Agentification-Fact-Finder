# Testing Guide

## Prerequisites
- Python 3.10+
- Created venv and installed requirements
- `.env` with at least one AI provider API key
- Optionally `TAVILY_API_KEY` for enhanced web search

## Quick Start

### CLI
```bash
source .venv/bin/activate
python run.py --list-models
python run.py --question "What is renewable energy?"
```

### Web UI
```bash
streamlit run src/apps/streamlit_app.py --server.port 8501
# Open http://localhost:8501
```

### Desktop App
```bash
python src/apps/desktop_app_qt.py
```

## Complexity-Driven Testing

The system automatically adapts its research approach based on query complexity. Use these sample questions to test different levels:

### 🎯 Level 1 - Basic Research (5 sources, 3 tasks, basic agents)
Simple factual queries requiring straightforward information gathering:

```bash
python run.py -q "What are the benefits of remote work?"
python run.py -q "What is blockchain technology?"
python run.py -q "What are the features of Python programming language?"
python run.py -q "What is renewable energy?"
python run.py -q "What are the uses of artificial intelligence?"
python run.py -q "What is cloud computing?"
python run.py -q "What are the advantages of electric vehicles?"
python run.py -q "What is machine learning?"
python run.py -q "What are the benefits of meditation?"
python run.py -q "What is quantum computing?"
```

### 🎯 Level 2 - Comparative Analysis (8 sources, 4 tasks, comparative agents)
Multi-option comparisons with systematic analysis across dimensions:

```bash
python run.py -q "Compare TensorFlow vs PyTorch for deep learning"
python run.py -q "Compare AWS vs Azure vs Google Cloud platforms"
python run.py -q "Compare iPhone vs Samsung Galaxy smartphones"
python run.py -q "Compare React vs Vue.js for web development"
python run.py -q "Compare electric vs hybrid vs gas vehicles"
python run.py -q "Compare Agile vs Waterfall project management"
python run.py -q "Compare renewable vs fossil fuel energy sources"
python run.py -q "Compare iOS vs Android mobile operating systems"
```

### 🎯 Level 3 - Complex Investigation (12 sources, 6 tasks, analytics enabled)
Multi-faceted analysis with temporal dimensions and perspective synthesis:

```bash
python run.py -q "How has remote work productivity changed from 2020 to 2024?"
python run.py -q "How has AI adoption in healthcare changed from 2020 to 2024?"
python run.py -q "How has cryptocurrency regulation evolved over time across different countries?"
python run.py -q "How has cloud computing adoption changed in small businesses over the past 5 years?"
python run.py -q "What are the evolving trends in renewable energy investment from 2020 to 2025?"
python run.py -q "How have cybersecurity threats changed for remote workers since the pandemic?"
```

### 🎯 Level 4 - Expert Challenge (20 sources, 8 tasks, full analytics + strategic thinking)
Multi-dimensional analytical synthesis with economic analysis and strategic implications:

```bash
python run.py -q "Analyze the economic impact of remote work on small businesses vs large corporations including productivity data"
python run.py -q "Analyze the economic impact of AI on small vs large tech companies including ROI data and market metrics"
python run.py -q "Assess the business and environmental impact of electric vehicles on automotive supply chains vs traditional manufacturers with cost-benefit analysis"
python run.py -q "Evaluate the strategic implications of cloud migration for SMBs versus enterprises including TCO analysis and productivity metrics"
python run.py -q "Analyze the economic and social impact of cryptocurrency adoption on developing vs developed economies with financial inclusion data"
```

## Complexity Testing Tools

### Run Classification Tests
```bash
# Test complexity classification accuracy
python test_complexity_system.py --accuracy

# Show all sample questions
python test_complexity_system.py --questions

# Run full test suite
python test_complexity_system.py
```

### Environment Variable Testing
```bash
# Set question via environment variable
DEMO_QUESTION="What is machine learning?" python run.py

# Test with specific model
AI_MODEL="gpt-4o" python run.py -q "Compare React vs Vue.js"
```

## Expected Behavior by Level

| Level | Sources | Tasks | Strategic Thinking | Conflict Detection | Analytics | Report Sections |
|-------|---------|-------|-------------------|-------------------|-----------|----------------|
| 1     | 5       | 3     | ❌                | ❌                | ❌        | 4              |
| 2     | 8       | 4     | ❌                | ✅                | ❌        | 6              |
| 3     | 12      | 6     | ❌                | ✅                | ✅        | 7              |
| 4     | 20      | 8     | ✅                | ✅                | ✅        | 13             |

## Array Format for Copy-Paste

For easy integration into web interfaces and desktop applications, here are the questions in JavaScript/Python array format:

### 🎯 Level 1 - Basic Research Questions
```javascript
const level1Questions = [
  "What are the benefits of remote work?",
  "What is blockchain technology?",
  "What are the features of Python programming language?",
  "What is renewable energy?",
  "What are the uses of artificial intelligence?",
  "What is cloud computing?",
  "What are the advantages of electric vehicles?",
  "What is machine learning?",
  "What are the benefits of meditation?",
  "What is quantum computing?"
];
```

```python
level_1_questions = [
    "What are the benefits of remote work?",
    "What is blockchain technology?",
    "What are the features of Python programming language?",
    "What is renewable energy?",
    "What are the uses of artificial intelligence?",
    "What is cloud computing?",
    "What are the advantages of electric vehicles?",
    "What is machine learning?",
    "What are the benefits of meditation?",
    "What is quantum computing?"
]
```

### 🎯 Level 2 - Comparative Analysis Questions
```javascript
const level2Questions = [
  "Compare TensorFlow vs PyTorch for deep learning",
  "Compare AWS vs Azure vs Google Cloud platforms",
  "Compare iPhone vs Samsung Galaxy smartphones",
  "Compare React vs Vue.js for web development",
  "Compare electric vs hybrid vs gas vehicles",
  "Compare Agile vs Waterfall project management",
  "Compare renewable vs fossil fuel energy sources",
  "Compare iOS vs Android mobile operating systems"
];
```

```python
level_2_questions = [
    "Compare TensorFlow vs PyTorch for deep learning",
    "Compare AWS vs Azure vs Google Cloud platforms",
    "Compare iPhone vs Samsung Galaxy smartphones",
    "Compare React vs Vue.js for web development",
    "Compare electric vs hybrid vs gas vehicles",
    "Compare Agile vs Waterfall project management",
    "Compare renewable vs fossil fuel energy sources",
    "Compare iOS vs Android mobile operating systems"
]
```

### 🎯 Level 3 - Complex Investigation Questions
```javascript
const level3Questions = [
  "How has remote work productivity changed from 2020 to 2024?",
  "How has AI adoption in healthcare changed from 2020 to 2024?",
  "How has cryptocurrency regulation evolved over time across different countries?",
  "How has cloud computing adoption changed in small businesses over the past 5 years?",
  "What are the evolving trends in renewable energy investment from 2020 to 2025?",
  "How have cybersecurity threats changed for remote workers since the pandemic?"
];
```

```python
level_3_questions = [
    "How has remote work productivity changed from 2020 to 2024?",
    "How has AI adoption in healthcare changed from 2020 to 2024?",
    "How has cryptocurrency regulation evolved over time across different countries?",
    "How has cloud computing adoption changed in small businesses over the past 5 years?",
    "What are the evolving trends in renewable energy investment from 2020 to 2025?",
    "How have cybersecurity threats changed for remote workers since the pandemic?"
]
```

### 🎯 Level 4 - Expert Challenge Questions
```javascript
const level4Questions = [
  "Analyze the economic impact of remote work on small businesses vs large corporations including productivity data",
  "Analyze the economic impact of AI on small vs large tech companies including ROI data and market metrics",
  "Assess the business and environmental impact of electric vehicles on automotive supply chains vs traditional manufacturers with cost-benefit analysis",
  "Evaluate the strategic implications of cloud migration for SMBs versus enterprises including TCO analysis and productivity metrics",
  "Analyze the economic and social impact of cryptocurrency adoption on developing vs developed economies with financial inclusion data"
];
```

```python
level_4_questions = [
    "Analyze the economic impact of remote work on small businesses vs large corporations including productivity data",
    "Analyze the economic impact of AI on small vs large tech companies including ROI data and market metrics",
    "Assess the business and environmental impact of electric vehicles on automotive supply chains vs traditional manufacturers with cost-benefit analysis",
    "Evaluate the strategic implications of cloud migration for SMBs versus enterprises including TCO analysis and productivity metrics",
    "Analyze the economic and social impact of cryptocurrency adoption on developing vs developed economies with financial inclusion data"
]
```

### 🎯 All Questions Combined
```javascript
const allQuestions = {
  level1: level1Questions,
  level2: level2Questions,
  level3: level3Questions,
  level4: level4Questions
};

// Flattened array of all questions
const allQuestionsFlat = [
  ...level1Questions,
  ...level2Questions,
  ...level3Questions,
  ...level4Questions
];
```

```python
all_questions = {
    "level_1": level_1_questions,
    "level_2": level_2_questions,
    "level_3": level_3_questions,
    "level_4": level_4_questions
}

# Flattened list of all questions
all_questions_flat = (
    level_1_questions +
    level_2_questions +
    level_3_questions +
    level_4_questions
)
```

### 🎯 Random Question Selector (JavaScript)
```javascript
// Get a random question from any level
function getRandomQuestion() {
  return allQuestionsFlat[Math.floor(Math.random() * allQuestionsFlat.length)];
}

// Get a random question from a specific level
function getRandomQuestionFromLevel(level) {
  const questions = allQuestions[`level${level}`];
  return questions[Math.floor(Math.random() * questions.length)];
}
```

### 🎯 Random Question Selector (Python)
```python
import random

# Get a random question from any level
def get_random_question():
    return random.choice(all_questions_flat)

# Get a random question from a specific level
def get_random_question_from_level(level):
    questions = all_questions[f"level_{level}"]
    return random.choice(questions)
```

## Test Scenarios

### Basic Research
```bash
python run.py --model gpt-4o --question "What are the benefits of electric cars?"
```

### Complex Investigation
```bash
python run.py --model claude-3-5-sonnet-20241022 --question "How has AI changed healthcare from 2020 to 2024?"
```

## Unit Tests

```bash
pytest tests/ -v
pytest tests/test_providers.py -v
```

## Troubleshooting
- **Missing API key:** Ensure `.env` has at least one provider API key
- **Empty web results:** Set `TAVILY_API_KEY` for enhanced search
- **Slow responses:** Use smaller models like `gpt-4o-mini`
