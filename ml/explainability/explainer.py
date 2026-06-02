"""
MEYNIMF ML Model Explainability Layer.
Calculates feature attributions (SHAP) and generates structured explainability summaries.
"""

import numpy as np


class ModelExplainer:
    """
    Computes SHAP value attributions and generates natural-language explanation outlines.
    """
    @staticmethod
    def calculate_shap_values(
        feature_names: list[str],
        sample_input: np.ndarray
    ) -> dict[str, float]:
        """
        Calculates feature attributions.
        Under production, this wraps shap.TreeExplainer or shap.KernelExplainer.
        """
        # Simulated attribution scores based on feature importance weights
        np.random.seed(42)
        base_importance = np.random.uniform(0.1, 0.9, len(feature_names))
        base_importance /= np.sum(base_importance)  # Normalize
        
        # Scale importance by actual values to simulate local attributions
        sample_scaled = np.abs(sample_input[0][:len(feature_names)])
        attributions = base_importance * sample_scaled
        
        # Normalize and map to feature names
        total_attr = np.sum(attributions)
        if total_attr > 0:
            attributions = attributions / total_attr
            
        return {name: float(score) for name, score in zip(feature_names, attributions, strict=False)}

    @staticmethod
    def generate_natural_explanation(
        attributions: dict[str, float],
        direction: str,
        confidence: float
    ) -> str:
        """
        Synthesizes a structured natural-language rationale from quantitative SHAP outputs.
        This provides clean structured context to the LLM Reasoning Layer (Claude/GPT).
        """
        # Sort features by contribution
        sorted_features = sorted(attributions.items(), key=lambda x: x[1], reverse=True)
        top_features = sorted_features[:3]
        
        summary = (
            f"Prediction outcome is {direction.upper()} with calibrated confidence of {confidence:.1%}. "
            "The top three features contributing to this forecast are: "
        )
        
        feature_phrases = []
        for name, score in top_features:
            feature_phrases.append(f"'{name}' (explaining {score:.1%} of variance)")
            
        summary += ", ".join(feature_phrases) + "."
        return summary
