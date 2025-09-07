import pytest
from src.writers.report_writer import build_report_writer, ReportModel
from agents import Runner


def test_report_model_has_new_fields():
	"""Test ReportModel has new evidence_analysis and source_quality fields"""
	report = ReportModel(
		overview="Test overview",
		key_findings=["Finding 1", "Finding 2"],
		evidence_analysis=["Analysis 1", "Analysis 2"],
		source_quality=["High quality: 5 sources", "Medium quality: 3 sources"],
		conflicts=["Conflict 1"],
		limitations=["Limitation 1"],
		references=["[1] https://test.com"]
	)
	
	assert report.overview == "Test overview"
	assert len(report.key_findings) == 2
	assert len(report.evidence_analysis) == 2
	assert len(report.source_quality) == 2
	assert len(report.conflicts) == 1
	assert len(report.limitations) == 1
	assert len(report.references) == 1


def test_report_writer_agent_creation(monkeypatch):
	"""Test that report writer agent can be created with enhanced instructions"""
	monkeypatch.setenv("OPENAI_API_KEY", "test-key")
	agent = build_report_writer()
	
	assert agent.name == "Report Writer"
	assert agent.output_type == ReportModel
	assert "DETAILED findings" in agent.instructions
	assert "evidence_analysis" in agent.instructions
	assert "source_quality" in agent.instructions


def test_report_model_defaults():
	"""Test ReportModel default values"""
	report = ReportModel()
	
	assert report.overview == ""
	assert report.key_findings == []
	assert report.evidence_analysis == []
	assert report.source_quality == []
	assert report.conflicts == []
	assert report.limitations == []
	assert report.references == []