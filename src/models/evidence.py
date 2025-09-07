from __future__ import annotations

from typing import List, Optional
from pydantic import BaseModel, Field


class EvidenceItem(BaseModel):
	metric: str = Field(..., description="e.g., productivity, satisfaction")
	population: str = Field(..., description="e.g., SMBs, Large Corporations")
	value: str = Field(..., description="numeric or percentage string if uncertain")
	unit: str = Field(default="", description="e.g., %, index, points")
	timeframe: Optional[str] = Field(default=None)
	geography: Optional[str] = Field(default=None)
	source_url: str = Field(...)
	quality: str = Field(..., description="High | Medium | Low")
	citation: str = Field(..., description="[n] index from citation store")
	claim: str = Field(..., description="short paraphrase of the evidence")


class EvidenceTable(BaseModel):
	items: List[EvidenceItem] = Field(default_factory=list)
