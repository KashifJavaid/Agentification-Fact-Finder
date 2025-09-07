import pytest
import numpy as np
from src.agents.data_analytics_agent import (
    build_data_analytics_agent, 
    analyze_evidence_data, 
    create_forecast_analysis,
    extract_numeric_data,
    calculate_basic_stats,
    detect_trends,
    identify_outliers,
    generate_visualizations,
    DataAnalyticsReport,
    StatisticalAnalysis,
    VisualizationSpec,
    ForecastModel
)
from src.models.evidence import EvidenceItem


def test_data_analytics_agent_creation(monkeypatch):
    """Test that data analytics agent can be created with proper configuration"""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    agent = build_data_analytics_agent()
    
    assert agent.name == "Data Analytics Agent"
    assert agent.output_type == DataAnalyticsReport
    assert "statistical analysis" in agent.instructions.lower()
    assert "visualization" in agent.instructions.lower()
    assert "forecasting" in agent.instructions.lower()


def test_extract_numeric_data():
    """Test numeric data extraction from evidence items"""
    evidence_items = [
        EvidenceItem(metric="Productivity", population="All workers", value="15.5% increase", 
                    timeframe="2023", source_url="test.com", quality="High", citation="[1]", 
                    claim="Productivity increased by 15.5%"),
        EvidenceItem(metric="Satisfaction", population="Remote workers", value="7.2 out of 10", 
                    timeframe="2023", source_url="test.com", quality="Medium", citation="[2]", 
                    claim="Satisfaction scored 7.2/10"),
        EvidenceItem(metric="Cost", population="SMBs", value="$50,000 savings", 
                    timeframe="2024", source_url="test.com", quality="High", citation="[3]", 
                    claim="Cost savings of $50k"),
        EvidenceItem(metric="Revenue", population="Tech companies", value="No numeric data here", 
                    timeframe="2024", source_url="test.com", quality="Low", citation="[4]", 
                    claim="Revenue info unavailable")
    ]
    
    numeric_data = extract_numeric_data(evidence_items)
    
    assert "Productivity" in numeric_data
    assert "Satisfaction" in numeric_data
    assert "Cost" in numeric_data
    assert "Revenue" not in numeric_data  # No extractable numbers
    
    assert 15.5 in numeric_data["Productivity"]
    assert 7.2 in numeric_data["Satisfaction"]
    assert 50.0 in numeric_data["Cost"]  # Extracted as "50" from "$50,000"


def test_calculate_basic_stats():
    """Test basic statistical calculations"""
    data = [10.0, 15.0, 20.0, 25.0, 30.0]
    stats = calculate_basic_stats(data)
    
    assert stats["mean"] == 20.0
    assert stats["median"] == 20.0
    assert stats["min"] == 10.0
    assert stats["max"] == 30.0
    assert stats["count"] == 5
    assert abs(stats["std_dev"] - np.std(data)) < 0.001


def test_calculate_basic_stats_empty():
    """Test basic stats with empty data"""
    stats = calculate_basic_stats([])
    assert stats == {}


def test_detect_trends():
    """Test trend detection functionality"""
    # Upward trend
    upward_data = [10.0, 12.0, 15.0, 18.0, 22.0]
    upward_trends = detect_trends(upward_data, "Test Metric")
    
    assert len(upward_trends) > 0
    assert any("upward trend" in trend.lower() for trend in upward_trends)
    
    # Downward trend  
    downward_data = [22.0, 18.0, 15.0, 12.0, 10.0]
    downward_trends = detect_trends(downward_data, "Test Metric")
    
    assert len(downward_trends) > 0
    assert any("downward trend" in trend.lower() for trend in downward_trends)
    
    # Stable data
    stable_data = [20.0, 20.1, 19.9, 20.0, 20.2]
    stable_trends = detect_trends(stable_data, "Test Metric")
    
    assert len(stable_trends) > 0
    assert any("stable" in trend.lower() for trend in stable_trends)


def test_identify_outliers():
    """Test outlier identification"""
    # Data with clear outliers
    data_with_outliers = [10.0, 12.0, 11.0, 13.0, 50.0, 9.0, 14.0]  # 50.0 is outlier
    outliers = identify_outliers(data_with_outliers, "Test Metric")
    
    assert len(outliers) > 0
    assert any("outlier" in outlier.lower() for outlier in outliers)
    assert any("50.0" in outlier for outlier in outliers)


def test_generate_visualizations():
    """Test visualization generation"""
    numeric_data = {
        "Productivity": [15.0, 18.0, 22.0, 25.0, 28.0],
        "Satisfaction": [7.0, 7.5, 8.0, 8.2, 8.5],
        "Cost": [100.0, 95.0, 90.0, 85.0, 80.0]
    }
    
    visualizations = generate_visualizations(numeric_data)
    
    assert len(visualizations) > 0
    
    # Should have trend charts for each metric
    chart_titles = [viz.title for viz in visualizations]
    assert any("Productivity" in title for title in chart_titles)
    assert any("Satisfaction" in title for title in chart_titles)
    
    # Should have comparison chart
    assert any("Comparison" in title for title in chart_titles)
    
    # Check chart types
    chart_types = [viz.chart_type for viz in visualizations]
    assert "line" in chart_types
    assert "bar" in chart_types


def test_analyze_evidence_data():
    """Test comprehensive evidence data analysis"""
    evidence_items = [
        EvidenceItem(metric="Productivity", population="Workers", value="15.5%", timeframe="2023-Q1", 
                    source_url="test1.com", quality="High", citation="[1]", claim="Productivity 15.5%"),
        EvidenceItem(metric="Productivity", population="Workers", value="18.2%", timeframe="2023-Q2", 
                    source_url="test2.com", quality="High", citation="[2]", claim="Productivity 18.2%"),
        EvidenceItem(metric="Productivity", population="Workers", value="22.1%", timeframe="2023-Q3", 
                    source_url="test3.com", quality="High", citation="[3]", claim="Productivity 22.1%"),
        EvidenceItem(metric="Satisfaction", population="Employees", value="7.2", timeframe="2023", 
                    source_url="test4.com", quality="Medium", citation="[4]", claim="Satisfaction 7.2"),
        EvidenceItem(metric="Satisfaction", population="Employees", value="8.1", timeframe="2024", 
                    source_url="test5.com", quality="Medium", citation="[5]", claim="Satisfaction 8.1"),
        EvidenceItem(metric="Cost", population="Companies", value="$50000", timeframe="2023", 
                    source_url="test6.com", quality="High", citation="[6]", claim="Cost $50k")
    ]
    
    report = analyze_evidence_data(evidence_items)
    
    assert isinstance(report, DataAnalyticsReport)
    assert "Analyzed" in report.overview
    assert len(report.key_insights) > 0
    assert len(report.visualizations) > 0
    assert report.statistical_analysis.confidence_level in ["low", "medium", "high"]
    
    # Should detect productivity trend
    assert any("Productivity" in insight for insight in report.key_insights)


def test_analyze_evidence_data_empty():
    """Test analysis with empty evidence"""
    report = analyze_evidence_data([])
    
    assert isinstance(report, DataAnalyticsReport)
    assert "No numeric data" in report.overview
    assert len(report.data_quality_notes) > 0


def test_analyze_evidence_data_no_numbers():
    """Test analysis with non-numeric evidence"""
    evidence_items = [
        EvidenceItem(metric="Trend", population="Users", value="Increasing popularity", timeframe="2023", 
                    source_url="test.com", quality="Medium", citation="[1]", claim="Trend is increasing"),
        EvidenceItem(metric="Status", population="Companies", value="Active development", timeframe="2024", 
                    source_url="test.com", quality="Low", citation="[2]", claim="Status is active")
    ]
    
    report = analyze_evidence_data(evidence_items)
    
    assert isinstance(report, DataAnalyticsReport)
    assert "No extractable numeric data" in report.overview


def test_create_forecast_analysis():
    """Test forecasting functionality"""
    evidence_items = [
        EvidenceItem(metric="Revenue", population="Companies", value="100000", timeframe="2021", 
                    source_url="test.com", quality="High", citation="[1]", claim="Revenue $100k"),
        EvidenceItem(metric="Revenue", population="Companies", value="120000", timeframe="2022", 
                    source_url="test.com", quality="High", citation="[2]", claim="Revenue $120k"),
        EvidenceItem(metric="Revenue", population="Companies", value="145000", timeframe="2023", 
                    source_url="test.com", quality="High", citation="[3]", claim="Revenue $145k"),
        EvidenceItem(metric="Revenue", population="Companies", value="175000", timeframe="2024", 
                    source_url="test.com", quality="High", citation="[4]", claim="Revenue $175k")
    ]
    
    forecast = create_forecast_analysis(evidence_items, "Revenue growth analysis")
    
    assert isinstance(forecast, ForecastModel)
    assert len(forecast.predictions) > 0
    assert len(forecast.scenarios) > 0
    assert len(forecast.assumptions) > 0
    assert forecast.forecast_type == "trend"
    
    # Should contain revenue forecasts
    assert any("Revenue" in prediction for prediction in forecast.predictions)


def test_create_forecast_analysis_insufficient_data():
    """Test forecasting with insufficient data"""
    evidence_items = [
        EvidenceItem(metric="Revenue", population="Companies", value="100000", timeframe="2023", 
                    source_url="test.com", quality="High", citation="[1]", claim="Revenue $100k")
    ]
    
    forecast = create_forecast_analysis(evidence_items, "Test question")
    
    assert forecast is None  # Should return None for insufficient data


def test_statistical_analysis_model():
    """Test StatisticalAnalysis model"""
    stats = StatisticalAnalysis(
        summary_stats={"metric1": {"mean": 10.0, "std_dev": 2.0}},
        trends=["Upward trend in metric1"],
        correlations=["Positive correlation between A and B"],
        outliers=["Outlier detected at 50.0"],
        confidence_level="high"
    )
    
    assert stats.summary_stats["metric1"]["mean"] == 10.0
    assert len(stats.trends) == 1
    assert len(stats.correlations) == 1
    assert len(stats.outliers) == 1
    assert stats.confidence_level == "high"


def test_visualization_spec_model():
    """Test VisualizationSpec model"""
    viz = VisualizationSpec(
        chart_type="line",
        title="Test Chart",
        x_axis="Time",
        y_axis="Value",
        description="Shows trend over time",
        data_points=[{"x": 1, "y": 10}, {"x": 2, "y": 15}]
    )
    
    assert viz.chart_type == "line"
    assert viz.title == "Test Chart"
    assert len(viz.data_points) == 2


def test_forecast_model():
    """Test ForecastModel model"""
    forecast = ForecastModel(
        forecast_type="trend",
        predictions=["Prediction 1", "Prediction 2"],
        scenarios=["Scenario 1", "Scenario 2"],
        assumptions=["Assumption 1"],
        uncertainty_factors=["Factor 1"]
    )
    
    assert forecast.forecast_type == "trend"
    assert len(forecast.predictions) == 2
    assert len(forecast.scenarios) == 2
    assert len(forecast.assumptions) == 1
    assert len(forecast.uncertainty_factors) == 1


def test_data_analytics_report_model():
    """Test DataAnalyticsReport model"""
    report = DataAnalyticsReport(
        overview="Test overview",
        statistical_analysis=StatisticalAnalysis(
            trends=["Trend 1"],
            confidence_level="medium"
        ),
        visualizations=[
            VisualizationSpec(
                chart_type="bar",
                title="Test Chart",
                x_axis="X",
                y_axis="Y",
                description="Test description"
            )
        ],
        key_insights=["Insight 1", "Insight 2"],
        data_quality_notes=["Note 1"]
    )
    
    assert report.overview == "Test overview"
    assert len(report.statistical_analysis.trends) == 1
    assert len(report.visualizations) == 1
    assert len(report.key_insights) == 2
    assert len(report.data_quality_notes) == 1