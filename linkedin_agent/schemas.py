from __future__ import annotations

from typing import TypedDict

from PIL import Image
from pydantic import BaseModel, Field


class AgentState(TypedDict, total=False):
    topic: str
    research_points: list[str]
    draft_post: str
    review_feedback: str
    need_feedback: bool
    revision_count: int
    image_prompt: str
    image_output: Image.Image


class ResearchOutput(BaseModel):
    research_points: list[str] = Field(
        description="Exactly 5 concise research points about the topic, each one sentence long."
    )


class LinkedinPostDraft(BaseModel):
    draft_post: str = Field(
        description=(
            "A draft of the LinkedIn post based on the research points. "
            "The post should be engaging and suitable for a professional audience on LinkedIn. "
            "The post should be around 150 to 250 words."
        )
    )


class EvaluatorOutput(BaseModel):
    is_good: bool = Field(
        description="Whether the draft post is good enough to publish."
    )


class FeedbackOutput(BaseModel):
    review_feedback: str = Field(
        description="Constructive feedback on how to improve the draft post."
    )


class ImagePromptOutput(BaseModel):
    image_prompt: str = Field(
        description=(
            "A prompt for generating an image for the LinkedIn post. "
            "The image should be relevant to the topic and visually appealing."
        )
    )
