
import re
from pathlib import Path

from sentence_transformers import CrossEncoder


class QAEngine:
    def __init__(self, vector_store):
        self.vector_store = vector_store

        # Local CrossEncoder model for reranking
        self.reranker = CrossEncoder(
            "cross-encoder/ms-marco-MiniLM-L-6-v2"
        )

        # Project page ranges in project_detail.pdf
        self.project_page_ranges = {
            "sentinelguard": (4, 6),
            "pricepulse": (7, 9),
            "demandcast": (10, 12),
            "documind": (13, 16)
        }

        # Strongly identifying terms from unrelated projects
        self.project_exclusions = {
            "demandcast": [
                "radiology", "x-ray", "xray", "mri",
                "pathology", "segmentation", "bleu-4",
                "dice similarity", "dicom", "mask r-cnn",
                "grad-cam", "brain tumor"
            ],
            "sentinelguard": [
                "radiology", "x-ray", "mri",
                "demand forecasting", "dynamic pricing",
                "document intelligence"
            ],
            "pricepulse": [
                "radiology", "x-ray", "mri",
                "banking fraud", "document intelligence",
                "temporal fusion transformer"
            ],
            "documind": [
                "radiology", "x-ray", "mri",
                "banking fraud", "temporal fusion transformer",
                "price elasticity"
            ]
        }

    def _is_project_relevant(self, text, project):
        """Reject passages containing strong unrelated-project markers."""

        text_lower = text.lower()

        exclusions = self.project_exclusions.get(project, [])

        return not any(
            term in text_lower
            for term in exclusions
        )

    def _get_tokens(self, text):
        """Convert text into normalized word tokens."""

        return set(
            re.findall(r"\b[a-zA-Z0-9_+-]+\b", text.lower())
        )

    def _is_duplicate(self, text, selected_texts, threshold=0.80):
        """
        Detect highly similar passages.

        The overlap coefficient helps identify repeated chunks,
        including chunks that share most of their content.
        """

        current_tokens = self._get_tokens(text)

        if not current_tokens:
            return True

        for selected_text in selected_texts:
            selected_tokens = self._get_tokens(selected_text)

            if not selected_tokens:
                continue

            intersection = len(
                current_tokens.intersection(selected_tokens)
            )

            smaller_set_size = min(
                len(current_tokens),
                len(selected_tokens)
            )

            similarity = intersection / smaller_set_size

            if similarity >= threshold:
                return True

        return False

    def _select_diverse_results(
        self,
        ranked_results,
        result_limit
    ):
        """
        Select relevant passages while reducing duplicates
        and encouraging different source pages.

        First pass: maximum one passage per page.
        Second pass: allow a second passage per page if needed.
        """

        selected = []
        selected_texts = []
        page_counts = {}

        # First pass: prefer different pages
        for item in ranked_results:

            if len(selected) >= result_limit:
                break

            page_key = (
                item.get("source", "unknown"),
                item.get("page", 0)
            )

            if page_counts.get(page_key, 0) >= 1:
                continue

            if self._is_duplicate(
                item["text"],
                selected_texts
            ):
                continue

            selected.append(item)
            selected_texts.append(item["text"])
            page_counts[page_key] = (
                page_counts.get(page_key, 0) + 1
            )

        # Second pass: allow another distinct passage
        # from an already selected page if required
        if len(selected) < result_limit:

            for item in ranked_results:

                if len(selected) >= result_limit:
                    break

                if item in selected:
                    continue

                page_key = (
                    item.get("source", "unknown"),
                    item.get("page", 0)
                )

                if page_counts.get(page_key, 0) >= 2:
                    continue

                if self._is_duplicate(
                    item["text"],
                    selected_texts
                ):
                    continue

                selected.append(item)
                selected_texts.append(item["text"])
                page_counts[page_key] = (
                    page_counts.get(page_key, 0) + 1
                )

        return selected

    def answer_question(self, question, top_k=5):

        if not question or not question.strip():
            raise ValueError("Please enter a question.")

        question_lower = question.lower()

        # Detect broad project overview questions
        is_project_overview = (
            "project" in question_lower
            and any(
                word in question_lower
                for word in [
                    "four",
                    "five",
                    "all",
                    "list",
                    "names",
                    "objectives",
                    "overview"
                ]
            )
        )

        # Identify a specifically requested project
        requested_project = next(
            (
                name
                for name in self.project_page_ranges
                if name in question_lower
            ),
            None
        )

        # Prepare additional retrieval queries
        queries = [question]

        if is_project_overview:
            queries.append(
                "Top 5 AI projects overview project names "
                "industry core AI technology business objectives"
            )

        elif requested_project == "documind":
            queries.append(
                "Document intelligence RAG assistant "
                "document question answering retrieval accuracy "
                "technical stack Python LangChain FAISS Qdrant "
                "HuggingFace Streamlit Gradio Docker AWS"
            )

        elif requested_project == "demandcast":
            queries.append(
                "Demand forecasting inventory intelligence "
                "sales history promotional calendar holiday dates "
                "web search trends inventory competitor pricing "
                "macroeconomic data multi-horizon forecasting "
                "probabilistic outputs TFT LSTM XGBoost SHAP "
                "PyTorch FastAPI Docker"
            )

        elif requested_project == "pricepulse":
            queries.append(
                "Dynamic pricing revenue optimization "
                "click events order history inventory levels "
                "competitor prices seasonal factors customer segments "
                "demand forecasting price elasticity modeling "
                "real-time inference Python XGBoost Random Forest "
                "FastAPI Kafka Streamlit Redis"
            )

        elif requested_project == "sentinelguard":
            queries.append(
                "Banking fraud detection transaction logs "
                "transaction amount timestamp merchant category "
                "country device IP risk score "
                "SHAP threshold optimization fraud recall "
                "false positive rate Python scikit-learn "
                "XGBoost Autoencoders FastAPI Docker"
            )

        # Retrieve and merge search candidates
        candidate_map = {}

        for search_query in queries:

            results = self.vector_store.search(
                search_query,
                top_k=15,
                semantic_weight=0.4
            )

            for result in results:

                key = (
                    result.get("source", "unknown"),
                    result.get("page", 0),
                    result["text"]
                )

                if key not in candidate_map:
                    candidate_map[key] = result.copy()

                else:
                    candidate_map[key]["score"] = max(
                        candidate_map[key]["score"],
                        result["score"]
                    )

        candidates = list(candidate_map.values())

        if not candidates:
            return {
                "answer": (
                    "No relevant information was found "
                    "in the uploaded documents."
                ),
                "sources": []
            }

        # Handle general project overview questions
        if is_project_overview:

            candidates = [
                item
                for item in candidates
                if (
                    Path(item.get("source", "")).name.lower()
                    == "project_detail.pdf"
                    and int(item.get("page", 0)) == 3
                )
            ]

            if not candidates:
                return {
                    "answer": (
                        "The project overview could not be "
                        "retrieved from the uploaded documents."
                    ),
                    "sources": []
                }

        # Strictly filter passages for a named project
        elif requested_project:

            start_page, end_page = (
                self.project_page_ranges[requested_project]
            )

            candidates = [
                item
                for item in candidates
                if (
                    Path(item.get("source", "")).name.lower()
                    == "project_detail.pdf"
                    and start_page <= int(item.get("page", 0)) <= end_page
                    and self._is_project_relevant(
                        item["text"],
                        requested_project
                    )
                )
            ]

            if not candidates:
                return {
                    "answer": (
                        "No sufficiently relevant passages were "
                        f"found for {requested_project.title()} "
                        "in the uploaded project document."
                    ),
                    "sources": []
                }

        # Rerank retrieved passages locally
        pairs = [
            [question, item["text"]]
            for item in candidates
        ]

        rerank_scores = self.reranker.predict(pairs)

        minimum = float(min(rerank_scores))
        maximum = float(max(rerank_scores))

        for item, score in zip(candidates, rerank_scores):

            if maximum > minimum:
                normalized_score = (
                    (float(score) - minimum)
                    / (maximum - minimum)
                )
            else:
                normalized_score = 0.5

            item["rerank_score"] = float(score)

            # Hybrid retrieval receives greater weight
            item["final_score"] = (
                0.95 * item["score"]
                + 0.05 * normalized_score
            )

        # Sort by relevance
        ranked_results = sorted(
            candidates,
            key=lambda item: item["final_score"],
            reverse=True
        )

        # Select final passages
        if is_project_overview:
            relevant_results = ranked_results[:1]

        else:
            result_limit = max(1, min(top_k, 3))

            relevant_results = self._select_diverse_results(
                ranked_results,
                result_limit
            )

        # Build answer and source references
        answer_parts = []
        sources = []

        for item in relevant_results:

            answer_parts.append(item["text"])

            sources.append({
                "document": item.get(
                    "source", "unknown.pdf"
                ),
                "page": item.get("page", 0),
                "retrieval_score": round(
                    float(item["score"]), 3
                ),
                "rerank_score": round(
                    float(item["rerank_score"]), 3
                ),
                "final_score": round(
                    float(item["final_score"]), 3
                )
            })

        return {
            "answer": "\n\n".join(answer_parts),
            "sources": sources
        }
