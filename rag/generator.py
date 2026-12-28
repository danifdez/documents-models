from lib.llm.config import get_llm_params
from lib.llm.prompts import get_prompt
from rag.types import RAGContext
from services.llm_service import get_llm_service


class Generator:
    """Check the evidence before generating an answer or an abstention."""

    def run(self, ctx: RAGContext) -> RAGContext:
        llm = get_llm_service(**get_llm_params("ask"))
        check = get_prompt("ask", "evidence_prompt.md").format(
            context=ctx.context_text, question=ctx.query,
        )
        decision = llm.chat(
            [{"role": "user", "content": check}],
            grammar='root ::= "YES" | "NO"',
            max_tokens=4,
            temperature=0.0,
        ).strip()
        if decision not in ("YES", "NO"):
            raise ValueError("Invalid evidence check result")
        if decision == "NO":
            ctx.prompt = get_prompt("ask", "abstain_prompt.md").format(question=ctx.query)
        ctx.response = llm.ask(ctx.prompt, max_tokens=ctx.max_tokens)
        return ctx
