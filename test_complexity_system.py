#!/usr/bin/env python3
"""
Test script to verify Agentification Fact Finder complexity-driven system integration.
"""

import asyncio
import os
from typing import Dict, Any
from src.models.query_classifier import classify_query_complexity, get_level_config, quick_classify_complexity

def get_sample_questions_by_level():
    """Return comprehensive sample questions organized by complexity level."""
    return {
        "Level 1 - Basic Research": [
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
        ],
        
        "Level 2 - Comparative Analysis": [
            "Compare remote work vs office work for productivity",
            "Compare TensorFlow vs PyTorch for deep learning",
            "Compare AWS vs Azure vs Google Cloud platforms", 
            "Compare iPhone vs Samsung Galaxy smartphones",
            "Compare React vs Vue.js for web development",
            "Compare electric vs hybrid vs gas vehicles",
            "Compare MySQL vs PostgreSQL databases",
            "Compare Agile vs Waterfall project management",
            "Compare renewable vs fossil fuel energy sources",
            "Compare iOS vs Android mobile operating systems"
        ],
        
        "Level 3 - Complex Investigation": [
            "How has remote work productivity changed from 2020 to 2024?",
            "How has AI adoption in healthcare changed from 2020 to 2024?",
            "What are the trends in electric vehicle adoption from different stakeholder perspectives?",
            "How has cryptocurrency regulation evolved over time across different countries?",
            "What are the changing perspectives on social media's impact on mental health?",
            "How has cloud computing adoption changed in small businesses over the past 5 years?", 
            "What are the evolving trends in renewable energy investment from 2020 to 2025?",
            "How have cybersecurity threats changed for remote workers since the pandemic?",
            "What are the shifting perspectives on gene editing ethics from scientific and religious viewpoints?",
            "How has the gig economy evolved in different industries from 2019 to 2024?"
        ],
        
        "Level 4 - Expert Challenge": [
            "Analyze the economic impact of remote work on small businesses vs large corporations including productivity data",
            "Analyze the economic impact of AI on small vs large tech companies including ROI data and market metrics",
            "Assess the business and environmental impact of electric vehicles on automotive supply chains vs traditional manufacturers with cost-benefit analysis",
            "Evaluate the strategic implications of cloud migration for SMBs versus enterprises including TCO analysis and productivity metrics",
            "Analyze the economic and social impact of cryptocurrency adoption on developing vs developed economies with financial inclusion data",
            "Assess the healthcare and economic implications of telemedicine growth on rural vs urban populations including access metrics",
            "Evaluate the business impact of renewable energy transition on traditional energy companies vs green startups with ROI analysis",
            "Analyze the cybersecurity and productivity implications of zero-trust architecture for financial services vs healthcare sectors",
            "Assess the economic impact of automation on manufacturing jobs in developed vs developing countries with employment data",
            "Evaluate the strategic and financial implications of 5G deployment for telecom operators vs technology companies including infrastructure costs"
        ]
    }

def print_all_sample_questions():
    """Print all sample questions organized by level for easy copying."""
    print("📋 **COMPREHENSIVE TEST QUESTIONS BY COMPLEXITY LEVEL**")
    print("=" * 80)
    
    questions_by_level = get_sample_questions_by_level()
    
    for level_name, questions in questions_by_level.items():
        print(f"\n🎯 **{level_name.upper()}**")
        print("-" * 60)
        for i, question in enumerate(questions, 1):
            predicted_level = quick_classify_complexity(question)
            expected_level = int(level_name.split()[1])
            status = "✅" if predicted_level == expected_level else f"❌ (got {predicted_level})"
            print(f"{i:2d}. {status} {question}")
        print()

def test_sample_classification_accuracy():
    """Test classification accuracy on all sample questions."""
    print("🎯 **TESTING CLASSIFICATION ACCURACY**")
    print("=" * 50)
    
    questions_by_level = get_sample_questions_by_level()
    total_questions = 0
    correct_classifications = 0
    
    for level_name, questions in questions_by_level.items():
        expected_level = int(level_name.split()[1])
        level_correct = 0
        
        print(f"\n📊 **{level_name}** (Expected: {expected_level})")
        print("-" * 40)
        
        for question in questions:
            predicted_level = quick_classify_complexity(question)
            is_correct = predicted_level == expected_level
            status = "✅" if is_correct else f"❌ ({predicted_level})"
            
            if is_correct:
                correct_classifications += 1
                level_correct += 1
            total_questions += 1
            
            print(f"  {status} {question[:60]}...")
        
        accuracy = (level_correct / len(questions)) * 100
        print(f"\n  📈 Level Accuracy: {level_correct}/{len(questions)} ({accuracy:.1f}%)")
    
    overall_accuracy = (correct_classifications / total_questions) * 100
    print(f"\n🎯 **OVERALL ACCURACY: {correct_classifications}/{total_questions} ({overall_accuracy:.1f}%)**")
    
    if overall_accuracy >= 80:
        print("✅ Classification system performing well!")
    elif overall_accuracy >= 60:
        print("⚠️ Classification system needs minor adjustments")
    else:
        print("❌ Classification system needs significant improvement")

def test_complexity_classification():
    """Test basic complexity classification."""
    print("🧪 Testing Complexity Classification System")
    print("=" * 50)
    
    test_cases = [
        ("What are the benefits of remote work?", 1),
        ("Compare remote work vs office work", 2), 
        ("How has remote work changed from 2020 to 2024?", 3),
        ("Analyze economic impact of remote work on SMBs vs large corps including data", 4),
    ]
    
    for question, expected_level in test_cases:
        actual_level = quick_classify_complexity(question)
        config = get_level_config(actual_level)
        status = "✅" if actual_level == expected_level else "❌"
        
        print(f"{status} Level {actual_level} (expected {expected_level}): {question}")
        print(f"   🔧 Config: {config['max_sources']} sources, {config['target_tasks']} tasks")
        print(f"   🤖 Agents: {', '.join(config['agent_pipeline'])}")
        print(f"   ⚙️  Features: conflicts={config['enable_conflicts']}, analytics={config['enable_analytics']}")
        print()

def test_level_configurations():
    """Test that each level has proper configuration."""
    print("🧪 Testing Level Configurations")
    print("=" * 30)
    
    for level in range(1, 5):
        config = get_level_config(level)
        print(f"📊 **Level {level}:**")
        print(f"   Sources: {config['max_sources']}")
        print(f"   Tasks: {config['target_tasks']}")
        print(f"   Search Depth: {config['search_depth']}")
        print(f"   Agent Pipeline: {config['agent_pipeline']}")
        print(f"   Report Sections: {len(config['report_sections'])} sections")
        print()

def test_mock_research_pipeline(question: str):
    """Mock test of the research pipeline with complexity adaptation."""
    print(f"🧪 Testing Research Pipeline for: '{question}'")
    print("=" * 60)
    
    # Classify complexity
    assessment = quick_classify_complexity(question) 
    config = get_level_config(assessment)
    
    print(f"🎯 Query classified as Level {assessment}")
    print(f"🔧 Configuration applied:")
    print(f"   • Max sources: {config['max_sources']}")
    print(f"   • Target tasks: {config['target_tasks']}")  
    print(f"   • Search depth: {config['search_depth']}")
    print()
    
    # Simulate agent pipeline
    print("🤖 Agent Pipeline:")
    for i, agent in enumerate(config['agent_pipeline'], 1):
        print(f"   {i}. {agent.replace('_', ' ').title()}")
    print()
    
    # Show conditional features
    print("⚙️  Conditional Features:")
    print(f"   • Strategic thinking: {'enabled' if config.get('enable_strategic_thinking', False) else 'disabled'}")
    print(f"   • Conflict detection: {'enabled' if config.get('enable_conflicts', False) else 'disabled'}")
    print(f"   • Analytics: {'enabled' if config.get('enable_analytics', False) else 'disabled'}")
    print()
    
    # Show expected report structure
    print("📝 Expected Report Sections:")
    for section in config['report_sections']:
        print(f"   • {section.replace('_', ' ').title()}")
    print()

def main():
    """Run the full test suite."""
    print("🚀 Agentification Fact Finder Test Suite")
    print("=" * 50)
    print()
    
    # Test classification
    test_complexity_classification()
    
    # Test configurations
    test_level_configurations()
    
    # Print all sample questions for easy reference
    print_all_sample_questions()
    
    # Test classification accuracy on all samples  
    test_sample_classification_accuracy()
    
    print("\n" + "=" * 80)
    print("🧪 **PIPELINE TESTING WITH SAMPLE QUESTIONS**")
    print("=" * 80)
    
    # Test pipeline with a few representative questions from each level
    representative_questions = [
        "What are the benefits of remote work?",  # Level 1
        "Compare remote work vs office work for productivity",  # Level 2
        "How has remote work productivity changed from 2020 to 2024?",  # Level 3
        "Analyze the economic impact of remote work on small businesses vs large corporations including productivity data"  # Level 4
    ]
    
    for question in representative_questions:
        test_mock_research_pipeline(question)
        print("-" * 80)
        print()
    
    print("✅ All tests completed!")
    print("\n📋 **COPY ANY QUESTION ABOVE TO TEST THE AGENTIFICATION FACT FINDER**")
    print("Run: python deep_research_system.py -q \"[your question here]\"")
    print("Or set environment variable: DEMO_QUESTION=\"[your question here]\"")

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        if sys.argv[1] == "--questions":
            print_all_sample_questions()
        elif sys.argv[1] == "--accuracy":
            test_sample_classification_accuracy()
        elif sys.argv[1] == "--help":
            print("🧪 Complexity System Test Options:")
            print("  python test_complexity_system.py              # Run full test suite")
            print("  python test_complexity_system.py --questions  # Show all sample questions")  
            print("  python test_complexity_system.py --accuracy   # Test classification accuracy")
            print("  python test_complexity_system.py --help       # Show this help")
    else:
        # Run full test suite by default
        main()