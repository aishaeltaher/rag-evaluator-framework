# RAG Evaluation Framework

**Strategic Objective**
Designed and implemented an automated evaluation framework to assess the quality of Retrieval-Augmented Generation (RAG) systems. The goal was to ensure AI-generated responses are accurate, relevant, and strictly grounded in the provided context, mitigating hallucination risks before enterprise deployment.

**Technical Execution**
*   **LLM-as-a-Judge Pattern:** Utilized the deepeval framework to orchestrate a Gemini-based evaluator model (gemini-3.1-flash-lite) that grades the outputs of other LLMs.
*   **Triad of Metrics:** Evaluated Contextual Relevancy (quality of retrieved context), Faithfulness/Groundedness (penalizing hallucinations), and Answer Relevancy (directness to user query).
*   **Automated Thresholding:** Implemented strict pass/fail thresholds (score >= 0.7) for each metric to create a deterministic testing pipeline.

**Tech Stack**
*   Python
*   DeepEval
*   Google Gemini API
