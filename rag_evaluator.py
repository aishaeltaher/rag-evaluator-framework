import os
from deepeval.models import GeminiModel
from deepeval.metrics import ContextualRelevancyMetric, FaithfulnessMetric, AnswerRelevancyMetric
from deepeval.test_case import LLMTestCase

def evaluate_rag_interaction(query: str, context: list[str], answer: str) -> dict:
    # Initialize the Gemini model
    model = GeminiModel(model="gemini-3.1-flash-lite-preview", api_key="YOUR_API_KEY_HERE")
    
    # Create the three DeepEval metrics
    context_relevancy = ContextualRelevancyMetric(threshold=0.7, model=model)
    faithfulness = FaithfulnessMetric(threshold=0.7, model=model)
    answer_relevancy = AnswerRelevancyMetric(threshold=0.7, model=model)
    
    # Construct the LLMTestCase
    test_case = LLMTestCase(
        input=query,
        actual_output=answer,
        retrieval_context=context
    )
    
    # Evaluate each metric
    context_relevancy.measure(test_case)
    faithfulness.measure(test_case)
    answer_relevancy.measure(test_case)
    
    # Determine pass/fail using the metric score vs threshold
    return {
        "context_relevance_pass": bool(context_relevancy.score >= 0.7),
        "groundedness_pass": bool(faithfulness.score >= 0.7),
        "answer_relevance_pass": bool(answer_relevancy.score >= 0.7)
    }