from agents.improvement_agent import improve_research_idea
from tests.sample_data import GAPS, IDEA_PROFILE, REVIEW

result = improve_research_idea(IDEA_PROFILE, GAPS, REVIEW, corpus_size=2)
print(result.model_dump_json(indent=2))