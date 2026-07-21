"""
Pydantic models used to force structured (JSON) output from every agent.
Every LLM call in this project asks the model to return JSON that validates
against one of these schemas. If validation fails, llm_client.py retries.
"""

from typing import List, Optional
from pydantic import BaseModel, Field


class PaperMetadata(BaseModel):
    title: str = Field(default="Unknown")
    authors: List[str] = Field(default_factory=list)
    year: Optional[str] = Field(default="Unknown")
    venue: Optional[str] = Field(default="Unknown")


class AnalysisResult(BaseModel):
    problem_statement: str
    methodology: str
    experiments: str
    key_findings: List[str]
    metadata: PaperMetadata


class SummaryResult(BaseModel):
    executive_summary: str = Field(
        description="150-200 word plain-language summary covering problem, approach, results"
    )
    word_count: int


class Citation(BaseModel):
    text: str = Field(description="The citation as it appears / can be reconstructed")
    context: Optional[str] = Field(
        default=None, description="Why/where this citation is used in the paper, if known"
    )


class CitationsResult(BaseModel):
    citations: List[Citation]
    total_found: int


class KeyInsightsResult(BaseModel):
    takeaways: List[str]
    practical_applications: List[str]
    limitations: List[str] = Field(default_factory=list)


class ReviewResult(BaseModel):
    score: int = Field(ge=1, le=10)
    feedback: str
    approved: bool
