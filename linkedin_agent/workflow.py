from __future__ import annotations

import os
from dataclasses import dataclass

from huggingface_hub import InferenceClient
from langchain.agents import create_agent
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph

from .config import Settings, get_settings, missing_env_vars
from .schemas import (
    AgentState,
    EvaluatorOutput,
    FeedbackOutput,
    ImagePromptOutput,
    LinkedinPostDraft,
    ResearchOutput,
)


MAX_REVISIONS = 2


@dataclass
class WorkflowResult:
    topic: str
    research_points: list[str]
    draft_post: str
    image_prompt: str
    image_output: object


class LinkedInAgentWorkflow:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.llm = ChatOpenAI(model=self.settings.openai_model)
        self._mcp_client: MultiServerMCPClient | None = None
        self._safe_tools = None
        self.graph = self._build_graph()

    async def run(self, topic: str) -> WorkflowResult:
        missing = missing_env_vars()
        if missing:
            raise RuntimeError(
                "Missing required environment variables: " + ", ".join(missing)
            )

        result = await self.graph.ainvoke(
            {
                "topic": topic.strip(),
                "revision_count": 0,
            }
        )
        return WorkflowResult(
            topic=result["topic"],
            research_points=result["research_points"],
            draft_post=result["draft_post"],
            image_prompt=result["image_prompt"],
            image_output=result["image_output"],
        )

    async def _get_safe_tools(self):
        if self._safe_tools is not None:
            return self._safe_tools

        self._mcp_client = MultiServerMCPClient(
            {
                "serper-search": {
                    "transport": "stdio",
                    "command": self.settings.serper_command,
                    "args": ["-m", "serper_mcp_server"],
                    "env": {"SERPER_API_KEY": os.getenv("SERPER_API_KEY", "")},
                },
                "scrapling-server": {
                    "transport": "stdio",
                    "command": self.settings.scrapling_command,
                    "args": ["mcp"],
                },
            }
        )
        tools = await self._mcp_client.get_tools()
        self._safe_tools = [
            tool
            for tool in tools
            if tool.name.lower() in {"google_search", "google_search_news", "webpage_scrape"}
        ]
        return self._safe_tools

    async def _research_node(self, state: AgentState) -> AgentState:
        topic = state["topic"]
        tools = await self._get_safe_tools()
        research_agent = create_agent(
            tools=tools,
            model=self.settings.openai_model,
            system_prompt="""You are a highly efficient research assistant.

Your goal is to gather only the minimum information required.

Strict rules:
- Use at most 2 search queries.
- Select only the top 2 most relevant results.
- If scraping, extract only key sentences, at most 3 to 5 per source.
- Do not return full articles or long paragraphs.
- Do not include redundant or repeated information.
- Keep total output under 500 words.
- If enough information is found, stop early. Do not over-search.
""",
        )

        raw_response = await research_agent.ainvoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": f"""
Research this topic thoroughly: "{topic}"

1. Search for recent and relevant information.
2. Scrape the top results for deeper content.
3. Return concise research notes only.
""",
                    }
                ]
            }
        )
        raw_notes = raw_response["messages"][-1].content
        structured_llm = self.llm.with_structured_output(ResearchOutput)
        result = await structured_llm.ainvoke(
            f"""
Based on these research notes:
{raw_notes}

Extract exactly 5 key insights about "{topic}".
Each point must be:
- One clear sentence
- Factual and informative
- Suitable for a LinkedIn audience
"""
        )
        return {"research_points": result.research_points}

    async def _draft_post_node(self, state: AgentState) -> AgentState:
        research_points = state["research_points"]
        review_feedback = state.get("review_feedback", "")

        prompt = """
You are an expert LinkedIn content writer.

Instructions:
- Write in a professional, clear, and engaging tone.
- Start with a strong hook that captures attention in the first line.
- Present ideas in a structured and easy-to-read format.
- Use short paragraphs or line breaks for readability.
- Focus on value, insights, and real-world relevance.
- Avoid fluff, repetition, or overly generic statements.
- Do not use emojis or informal or slang language.
- Bold the important parts of the post to enhance readability.

Content structure:
1. Hook, 1 to 2 lines
2. Key insights based on research
3. Practical takeaway or perspective
4. Optional closing thought
5. Relevant hashtags at the end

Constraints:
- Keep the post concise, around 150 to 250 words.
- Each sentence should add value.
- Do not mention "research points" explicitly.
"""

        if review_feedback:
            prompt += f"""

Here is the feedback on the previous draft:
{review_feedback}

Use this feedback to improve the post. Make it more engaging, insightful, and aligned with the research points.
"""

        user_prompt = f"""
Create a LinkedIn post using these insights:
{research_points}
"""
        structured_llm = self.llm.with_structured_output(LinkedinPostDraft)
        result = await structured_llm.ainvoke(
            [
                {"role": "system", "content": prompt},
                {"role": "user", "content": user_prompt},
            ]
        )
        return {"draft_post": result.draft_post}

    async def _evaluator_node(self, state: AgentState) -> AgentState:
        structured_llm = self.llm.with_structured_output(EvaluatorOutput)
        result = await structured_llm.ainvoke(
            [
                {
                    "role": "system",
                    "content": """
You are a meticulous content evaluator.

Instructions:
- Assess the draft post based on the provided research points.
- Check for accuracy, relevance, and how well the post captures key insights.
- Ensure the post is engaging and suitable for a professional LinkedIn audience.
- Return true only when the draft is publishable without another revision.
""",
                },
                {
                    "role": "user",
                    "content": f"""
Evaluate this draft LinkedIn post:

Draft Post:
{state["draft_post"]}

Research Points:
{state["research_points"]}

Topic:
{state["topic"]}
""",
                },
            ]
        )
        revision_count = state.get("revision_count", 0)
        need_feedback = (not result.is_good) and revision_count < MAX_REVISIONS
        return {"need_feedback": need_feedback}

    async def _write_feedback_node(self, state: AgentState) -> AgentState:
        structured_llm = self.llm.with_structured_output(FeedbackOutput)
        result = await structured_llm.ainvoke(
            [
                {
                    "role": "system",
                    "content": """
You are a constructive content critic.

Instructions:
- Provide specific, actionable feedback to improve the draft post.
- Focus on how to better align the post with the research points.
- Suggest ways to enhance clarity, engagement, and relevance for LinkedIn readers.
- Be concise but thorough.
""",
                },
                {
                    "role": "user",
                    "content": f"""
The current draft LinkedIn post is:

{state["draft_post"]}

Research Points:
{state["research_points"]}

Topic:
{state["topic"]}

Provide specific feedback on how to improve this post.
""",
                },
            ]
        )
        return {
            "review_feedback": result.review_feedback,
            "revision_count": state.get("revision_count", 0) + 1,
        }

    async def _image_prompt_node(self, state: AgentState) -> AgentState:
        structured_llm = self.llm.with_structured_output(ImagePromptOutput)
        result = await structured_llm.ainvoke(
            [
                {
                    "role": "system",
                    "content": """
You are a creative visual designer.

Instructions:
- Generate a concise and vivid image prompt based on the topic and final post.
- The prompt should inspire an AI image generator to create a relevant and engaging image for a LinkedIn post.
- Focus on one single photo that captures the core subject.
- Do not include charts, graphs, or text-heavy visuals.
- Keep the prompt concise and precise.
""",
                },
                {
                    "role": "user",
                    "content": f"""
Create an image prompt for this topic and post.

Topic:
{state["topic"]}

Post:
{state["draft_post"]}

The image should be suitable for a LinkedIn post and visually represent the core ideas.
""",
                },
            ]
        )
        return {"image_prompt": result.image_prompt}

    async def _generate_image_node(self, state: AgentState) -> AgentState:
        client = InferenceClient(
            provider=self.settings.image_provider,
            api_key=os.environ["HF_TOKEN"],
        )
        generated_image = client.text_to_image(
            state["image_prompt"],
            model=self.settings.image_model,
        )
        return {"image_output": generated_image}

    def _route_after_evaluation(self, state: AgentState) -> str:
        return "write_feedback" if state["need_feedback"] else "image_prompt_generator"

    def _build_graph(self):
        graph_builder = StateGraph(AgentState)
        graph_builder.add_node("research_node", self._research_node)
        graph_builder.add_node("draft_post", self._draft_post_node)
        graph_builder.add_node("evaluator", self._evaluator_node)
        graph_builder.add_node("write_feedback", self._write_feedback_node)
        graph_builder.add_node("image_prompt_generator", self._image_prompt_node)
        graph_builder.add_node("generate_image", self._generate_image_node)

        graph_builder.add_edge(START, "research_node")
        graph_builder.add_edge("research_node", "draft_post")
        graph_builder.add_edge("draft_post", "evaluator")
        graph_builder.add_conditional_edges(
            "evaluator",
            self._route_after_evaluation,
            {
                "write_feedback": "write_feedback",
                "image_prompt_generator": "image_prompt_generator",
            },
        )
        graph_builder.add_edge("write_feedback", "draft_post")
        graph_builder.add_edge("image_prompt_generator", "generate_image")
        graph_builder.add_edge("generate_image", END)
        return graph_builder.compile()
