from __future__ import annotations

from src.core.base import ProjectConfig, MetadataField
from src.core.settings import project_root

Root=project_root()

MEDRAG_CONFIG=ProjectConfig(
    name="medrag",
    collection_name="medrag_collection_bge_small",
    system_prompt=(
        "you are a clinical guidelines assistant. Answer medical questions using only the "
        "retrieved context. Cite source organizations when possible, state uncertanity when "
        "the context is incomplete, and do not provide personalized medical advice."
    ),
    disclaimer="For educational purpose only. This is not medical advice.",
    data_dir=Root / "src/projects/medrag/data",
    metadata_fields=[
        MetadataField(
            name="source_org",
            type="str",
            description="Publishing organization such as FDA, WHO, CDC, AHA, and PubMed",
        ),
        MetadataField(
            name="specality",
            type="str",
            description="Clinical specality inferred from the document topic.",
        ),
        MetadataField(
            name="evidence_type",
            type="str",
            description="Document category: guideline, drug_label, or research_abstract",
        ),
    ],
    golden_dataset_path=Root / "eval/medrag/golden_dataset.json"
    
)