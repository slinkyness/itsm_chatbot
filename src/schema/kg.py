"""src/schema/kg.py: Pydantic models for the knowledge-base search contract."""

from typing import Literal

from pydantic import BaseModel

# "itsm_kb" (ServiceNow sn_km_api, via agent/tools.py::query_itsm_knowledge_base)
# and "external_rag" (SharePoint-shaped stub, via query_external_rag) - the
# two sources the RAG/KB query stub covers (the MCP/Confluence stub is
# explicitly deferred). Tagging by source is
# what lets self-help logging attribute a deflected ticket to the integration
# that actually earned it, instead of collapsing every source into one
# undifferentiated number.
KBSource = Literal["itsm_kb", "external_rag"]


class KBArticle(BaseModel):
    """One knowledge-base hit offered to the user as self-help, normalised from either source
    by agent/tools.py (`_map_sn_km_article`, `_map_sharepoint_result`).

    Attributes:
        article_id: Source-native id (sn_km_api `id`; the document `Path` for external_rag).
        title: Display title; a placeholder when the source gave none.
        snippet: Highlighted summary text shown under the title (may be empty).
        url: Link to the full article (the document path for external_rag).
        relevance_score: The source's own score, passed through unscaled, so it is only
            comparable within one source's results. Note: enrichment_node (agent/nodes.py)
            still applies one agent.self_help_min_relevance threshold to both sources.
        source: Which integration produced the hit (`KBSource`).
    """

    article_id: str
    title: str
    snippet: str
    url: str
    relevance_score: float
    source: KBSource
