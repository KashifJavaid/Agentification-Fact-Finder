"""
Data Analytics & Modeling Agent for Agentification Fact Finder

This agent provides statistical analysis, visualization generation, and forecasting
capabilities to enhance research insights with quantitative analysis.
"""

import os
import re
import json
import numpy as np
from typing import List, Dict, Any, Optional, Union
from pydantic import BaseModel, Field
from agents import Agent
from src.core.settings import build_model_settings, get_model_string
from src.models.evidence import EvidenceItem


class StatisticalAnalysis(BaseModel):
    """Statistical analysis results"""
    summary_stats: Dict[str, Dict[str, float]] = Field(default_factory=dict, description="Nested dict: metric -> {mean, std_dev, etc.}")
    trends: List[str] = Field(default_factory=list, description="Identified trends and patterns")
    correlations: List[str] = Field(default_factory=list, description="Correlation insights")
    outliers: List[str] = Field(default_factory=list, description="Notable outliers or anomalies")
    confidence_level: str = Field(default="medium", description="Confidence in analysis: low/medium/high")


class VisualizationSpec(BaseModel):
    """Specification for a visualization"""
    chart_type: str = Field(description="Type of chart: line, bar, scatter, heatmap, etc.")
    title: str = Field(description="Chart title")
    x_axis: str = Field(description="X-axis label/data")
    y_axis: str = Field(description="Y-axis label/data") 
    description: str = Field(description="What this chart shows")
    data_points: List[Dict[str, Any]] = Field(default_factory=list, description="Chart data points")


class ForecastModel(BaseModel):
    """Forecasting and scenario analysis"""
    forecast_type: str = Field(description="Type of forecast: trend, growth, scenario")
    predictions: List[str] = Field(default_factory=list, description="Key predictions")
    scenarios: List[str] = Field(default_factory=list, description="Different scenario outcomes")
    assumptions: List[str] = Field(default_factory=list, description="Key assumptions made")
    uncertainty_factors: List[str] = Field(default_factory=list, description="Factors that could change outcomes")


class DataAnalyticsReport(BaseModel):
    """Complete data analytics report"""
    overview: str = Field(default="", description="Overview of the analysis")
    statistical_analysis: StatisticalAnalysis = Field(default_factory=StatisticalAnalysis)
    visualizations: List[VisualizationSpec] = Field(default_factory=list, description="Recommended visualizations")
    forecast: Optional[ForecastModel] = Field(default=None, description="Forecasting analysis if applicable")
    key_insights: List[str] = Field(default_factory=list, description="Key quantitative insights")
    data_quality_notes: List[str] = Field(default_factory=list, description="Notes about data quality/limitations")


def extract_numeric_data(evidence_items: List[EvidenceItem]) -> Dict[str, List[float]]:
    """Extract numeric data from evidence items for analysis"""
    numeric_data = {}
    
    for item in evidence_items:
        metric = getattr(item, 'metric', '')
        value = getattr(item, 'value', '')
        
        # Try to extract numeric values from the value string
        numbers = re.findall(r'-?\d+\.?\d*', str(value))
        if numbers:
            numeric_values = [float(n) for n in numbers if n.replace('.', '').replace('-', '').isdigit()]
            if numeric_values:
                if metric not in numeric_data:
                    numeric_data[metric] = []
                numeric_data[metric].extend(numeric_values)
    
    return numeric_data


def calculate_basic_stats(data: List[float]) -> Dict[str, float]:
    """Calculate basic statistical measures"""
    if not data:
        return {}
    
    data_array = np.array(data)
    return {
        "mean": float(np.mean(data_array)),
        "median": float(np.median(data_array)),
        "std_dev": float(np.std(data_array)),
        "min": float(np.min(data_array)),
        "max": float(np.max(data_array)),
        "count": len(data)
    }


def detect_trends(data: List[float], metric_name: str) -> List[str]:
    """Detect trends in numeric data"""
    if len(data) < 3:
        return []
    
    trends = []
    data_array = np.array(data)
    
    # Simple trend detection
    if len(data) >= 3:
        # Calculate moving average trend
        recent_avg = np.mean(data_array[-3:])
        early_avg = np.mean(data_array[:3])
        
        if recent_avg > early_avg * 1.1:
            trends.append(f"{metric_name} shows upward trend (recent: {recent_avg:.2f} vs early: {early_avg:.2f})")
        elif recent_avg < early_avg * 0.9:
            trends.append(f"{metric_name} shows downward trend (recent: {recent_avg:.2f} vs early: {early_avg:.2f})")
        else:
            trends.append(f"{metric_name} remains relatively stable")
    
    # Volatility analysis
    volatility = np.std(data_array) / np.mean(data_array) if np.mean(data_array) != 0 else 0
    if volatility > 0.3:
        trends.append(f"{metric_name} shows high volatility (CV: {volatility:.2f})")
    elif volatility < 0.1:
        trends.append(f"{metric_name} shows low volatility (CV: {volatility:.2f})")
    
    return trends


def identify_outliers(data: List[float], metric_name: str) -> List[str]:
    """Identify statistical outliers"""
    if len(data) < 4:
        return []
    
    outliers = []
    data_array = np.array(data)
    
    # IQR method for outlier detection
    q75, q25 = np.percentile(data_array, [75, 25])
    iqr = q75 - q25
    lower_bound = q25 - (iqr * 1.5)
    upper_bound = q75 + (iqr * 1.5)
    
    outlier_values = data_array[(data_array < lower_bound) | (data_array > upper_bound)]
    
    if len(outlier_values) > 0:
        outliers.append(f"{metric_name}: {len(outlier_values)} outliers detected (values: {outlier_values.tolist()})")
    
    return outliers


def generate_visualizations(numeric_data: Dict[str, List[float]]) -> List[VisualizationSpec]:
    """Generate visualization specifications based on data"""
    visualizations = []
    
    for metric, values in numeric_data.items():
        if len(values) >= 2:
            # Time series or trend chart
            visualizations.append(VisualizationSpec(
                chart_type="line",
                title=f"{metric} Trend Analysis",
                x_axis="Time Period",
                y_axis=metric,
                description=f"Shows the trend of {metric} over time",
                data_points=[{"x": i, "y": v} for i, v in enumerate(values)]
            ))
            
            # Distribution chart if enough data points
            if len(values) >= 5:
                visualizations.append(VisualizationSpec(
                    chart_type="histogram",
                    title=f"{metric} Distribution",
                    x_axis=metric,
                    y_axis="Frequency",
                    description=f"Shows the distribution of {metric} values",
                    data_points=[{"value": v} for v in values]
                ))
    
    # Comparison chart if multiple metrics
    if len(numeric_data) >= 2:
        metrics = list(numeric_data.keys())[:3]  # Limit to top 3 metrics
        comparison_data = []
        for metric in metrics:
            avg_value = np.mean(numeric_data[metric])
            comparison_data.append({"metric": metric, "value": avg_value})
        
        visualizations.append(VisualizationSpec(
            chart_type="bar",
            title="Metric Comparison",
            x_axis="Metrics",
            y_axis="Average Value",
            description="Compares average values across different metrics",
            data_points=comparison_data
        ))
    
    return visualizations


def build_data_analytics_agent() -> Agent[str]:
    """Build the data analytics and modeling agent"""
    settings = build_model_settings()
    model_name = get_model_string()
    
    instructions = """You are a Data Analytics & Modeling Agent specializing in statistical analysis and quantitative research.

Your role is to:
1. Perform statistical analysis on research data
2. Identify trends, patterns, and correlations
3. Generate visualization recommendations
4. Provide forecasting and scenario analysis when possible
5. Assess data quality and limitations

When analyzing data:
- Calculate descriptive statistics (mean, median, standard deviation)
- Identify trends and patterns
- Look for outliers and anomalies
- Suggest appropriate visualizations
- Provide forecasting insights when data supports it
- Note data quality limitations

Respond with structured JSON following the DataAnalyticsReport schema.
Focus on actionable insights and clear explanations of statistical findings.
Be honest about uncertainty and data limitations.

Example analysis approach:
- "The productivity data shows a 15% increase over 6 months with low volatility"
- "Three outliers detected in the satisfaction scores (values: 2.1, 8.9, 9.2)"
- "Correlation analysis suggests inverse relationship between remote work % and office costs"
- "Forecast: Based on current trend, expect 20-25% growth in next quarter"
"""

    return Agent(
        name="Data Analytics Agent",
        instructions=instructions,
        model=model_name,
        model_settings=settings,
        output_type=DataAnalyticsReport
    )


def analyze_evidence_data(evidence_items: List[EvidenceItem]) -> DataAnalyticsReport:
    """
    Perform comprehensive data analysis on evidence items
    This is a Python-based analysis that complements the AI agent
    """
    if not evidence_items:
        return DataAnalyticsReport(
            overview="No numeric data available for analysis",
            data_quality_notes=["No evidence items provided for analysis"]
        )
    
    # Extract numeric data
    numeric_data = extract_numeric_data(evidence_items)
    
    if not numeric_data:
        return DataAnalyticsReport(
            overview="No extractable numeric data found in evidence items",
            data_quality_notes=["Evidence items contain no parseable numeric values"]
        )
    
    # Perform statistical analysis
    all_trends = []
    all_outliers = []
    summary_stats = {}
    
    for metric, values in numeric_data.items():
        if len(values) >= 2:
            stats = calculate_basic_stats(values)
            summary_stats[metric] = stats
            
            trends = detect_trends(values, metric)
            all_trends.extend(trends)
            
            outliers = identify_outliers(values, metric)
            all_outliers.extend(outliers)
    
    # Generate visualizations
    visualizations = generate_visualizations(numeric_data)
    
    # Create insights
    key_insights = []
    for metric, stats in summary_stats.items():
        if stats:
            key_insights.append(
                f"{metric}: μ={stats.get('mean', 0):.2f}, σ={stats.get('std_dev', 0):.2f}, "
                f"range=[{stats.get('min', 0):.2f}, {stats.get('max', 0):.2f}] (n={stats.get('count', 0)})"
            )
    
    # Data quality assessment
    data_quality_notes = []
    total_metrics = len(numeric_data)
    total_data_points = sum(len(values) for values in numeric_data.values())
    
    if total_data_points < 10:
        data_quality_notes.append("Limited data points available - analysis may have reduced reliability")
    
    if any(len(values) < 3 for values in numeric_data.values()):
        data_quality_notes.append("Some metrics have insufficient data for trend analysis")
    
    # Determine confidence level
    confidence = "high" if total_data_points >= 20 else "medium" if total_data_points >= 10 else "low"
    
    return DataAnalyticsReport(
        overview=f"Analyzed {total_metrics} metrics with {total_data_points} total data points. "
                f"Statistical analysis reveals trends, outliers, and patterns in the research data.",
        statistical_analysis=StatisticalAnalysis(
            summary_stats=summary_stats,
            trends=all_trends,
            outliers=all_outliers,
            confidence_level=confidence
        ),
        visualizations=visualizations,
        key_insights=key_insights,
        data_quality_notes=data_quality_notes
    )


def create_forecast_analysis(evidence_items: List[EvidenceItem], research_question: str) -> Optional[ForecastModel]:
    """Create forecasting analysis if time-series data is available"""
    numeric_data = extract_numeric_data(evidence_items)
    
    if not numeric_data:
        return None
    
    # Look for time-based patterns
    time_based_metrics = []
    for metric, values in numeric_data.items():
        if len(values) >= 4:  # Need minimum data for forecasting
            time_based_metrics.append((metric, values))
    
    if not time_based_metrics:
        return None
    
    predictions = []
    scenarios = []
    assumptions = []
    uncertainty_factors = []
    
    for metric, values in time_based_metrics:
        # Simple trend-based forecast
        recent_trend = np.mean(np.diff(values[-3:]))  # Average change in last 3 points
        last_value = values[-1]
        forecast_value = last_value + (recent_trend * 2)  # 2 periods ahead
        
        predictions.append(f"{metric}: Projected value of {forecast_value:.2f} based on recent trend")
        
        # Scenario analysis
        optimistic = forecast_value * 1.2
        pessimistic = forecast_value * 0.8
        scenarios.append(f"{metric} scenarios: Optimistic: {optimistic:.2f}, Base: {forecast_value:.2f}, Pessimistic: {pessimistic:.2f}")
        
        assumptions.append(f"Linear trend continuation for {metric}")
        uncertainty_factors.append(f"External factors affecting {metric} (policy changes, market conditions)")
    
    if predictions:
        return ForecastModel(
            forecast_type="trend",
            predictions=predictions,
            scenarios=scenarios,
            assumptions=assumptions,
            uncertainty_factors=uncertainty_factors
        )
    
    return None