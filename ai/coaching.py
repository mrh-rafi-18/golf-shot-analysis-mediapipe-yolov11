"""Langchain GEMINI AI integration module for coaching feedback"""
import json
import logging
from typing import Dict, List, Optional
from pydantic import BaseModel, Field
# Assuming these are your existing project models
from models.swing_phase import PhaseTimingMetrics
from models.faults import FaultData
from models.scoring import ScoreCard
from models.analysis import CoachingFeedback, drills
from core.config import settings
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel
from langchain.messages import HumanMessage, AIMessage, SystemMessage
from dotenv import load_dotenv
from time import sleep

logger = logging.getLogger(__name__)

class CoachingAI:
    """Generate AI-powered coaching feedback using Google Gemini 2.0"""
    
    def __init__(self):
        """Initialize Gemini client with configuration from settings"""
        if not settings.GEMINI_API_KEY:
            logger.warning("Gemini API key not set. AI feedback will be disabled.")
            self.enabled = False
            self.client = None
        else:
            load_dotenv()
            self.enabled = True
        
        self.model = settings.GEMINI_MODEL or "gemini-2.5-flash"
        self.max_tokens = settings.GEMINI_MAX_TOKENS or 1000
        self.temperature = settings.GEMINI_TEMPERATURE or 0.7

    def generate_feedback(
        self,
        timing_metrics: PhaseTimingMetrics,
        fault_data: FaultData,
        scorecard: ScoreCard,
        language: str = "en"
    ) -> CoachingFeedback:
        """
        Generate comprehensive coaching feedback using structured output.
        """
        if not self.enabled:
            return self._generate_fallback_feedback(fault_data, scorecard)
        
        try:
            # 1. Prepare data summary
            metrics_summary = self._prepare_metrics_summary(
                timing_metrics, fault_data, scorecard
            )


            system_msg = SystemMessage(self._build_system_prompt(language))
            human_msg = HumanMessage(self._build_user_prompt(metrics_summary))


            messages = [system_msg, human_msg]


            model = ChatGoogleGenerativeAI(
                model=self.model,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                max_retries=5,
            )

            structured_model= model.with_structured_output(
                schema=CoachingFeedback.model_json_schema(), method="json_schema"
            )


            MAX_RETRIES = 10

            coaching_feedback = None
            for attempt in range(1, MAX_RETRIES + 1):
                response = structured_model.invoke(messages)  # call the model
                
                # Check if response has the required fields
                if (response
                    and "overall_summary" in response
                    and "key_strengths" in response
                    and "improvement_areas" in response
                    and "coaching_tips" in response
                    and "practice_focus" in response
                    and "drill_recommendations" in response
                ):
                    try:
                        coaching_feedback = CoachingFeedback(
                            overall_summary=response["overall_summary"],
                            key_strengths=response.get("key_strengths", []),
                            improvement_areas=response.get("improvement_areas", []),
                            coaching_tips=response.get("coaching_tips", []),
                            practice_focus=response.get("practice_focus", []),
                            drill_recommendations=[
                                drills(
                                    drill_name=drill.get("drill_name", "Unnamed drill"),
                                    execution_step=drill.get("execution_step", [])
                                )
                                for drill in response["drill_recommendations"]
                            ]
                        )
                        break  # success, exit the retry loop
                    except Exception as e:
                        print(f"Attempt {attempt}: failed to parse structured output: {e}")
                
                # If failed, optionally wait a bit before retrying
                print(f"Attempt {attempt} failed, retrying...")
                sleep(1)  # optional short delay

            logger.info("Successfully generated AI coaching feedback.")
            return coaching_feedback
        
        except Exception as e:
            logger.error(f"Error generating AI feedback: {str(e)}", exc_info=True)
            return self._generate_fallback_feedback(fault_data, scorecard)



    def _prepare_metrics_summary(
        self,
        timing: PhaseTimingMetrics,
        faults: FaultData,
        scores: ScoreCard
    ) -> Dict:
        """Aggregates raw metrics into a readable format for the LLM"""
        return {
            "timing": {
                "tempo_ratio": round(timing.tempo_ratio, 2),
                "backswing_ms": round(timing.backswing_time_ms, 1),
                "downswing_ms": round(timing.downswing_time_ms, 1),
                "total_ms": round(timing.total_swing_duration_ms, 1)
            },
            "faults": {
                "count": faults.total_faults,
                "critical": [
                    {"type": f.fault_type.value, "desc": f.description, "impact": f.impact}
                    for f in faults.critical_faults
                ],
                "moderate": [
                    {"type": f.fault_type.value, "desc": f.description}
                    for f in faults.moderate_faults
                ]
            },
            "scores": {
                "overall": round(scores.overall_score, 1),
                "skill_level": scores.skill_level,
                "balance": round(scores.balance_score, 1),
                "tempo": round(scores.tempo_score, 1),
                "power": round(scores.power_score, 1)
            }
        }

    def _build_system_prompt(self, language: str) -> str:
        """Configures the persona and language of the AI coach"""
        lang_instructions = {
            "bn": "Respond strictly in Bengali (বাংলা).",
            "banglish": "Respond in Banglish (Bengali spoken using English/Latin alphabet).",
            "en": "Respond in professional English."
        }
        instruction = lang_instructions.get(language, lang_instructions["en"])

        return (
            f"You are an elite PGA-certified Golf Coach and Biomechanics Specialist. {instruction} "
            "Analyze the user's swing data. Be encouraging but technically precise. "
            "Focus on the most impactful 'Low Hanging Fruit' first to help them improve quickly."
        )

    def _build_user_prompt(self, summary: Dict) -> str:
        """Formats the data for the AI analysis"""
        return f"""
        Analyze this golf swing data:
        
        METRICS:
        - Tempo: {summary['timing']['tempo_ratio']} (Ideal is ~3.0)
        - Scores: Overall {summary['scores']['overall']}, Power {summary['scores']['power']}, Balance {summary['scores']['balance']}
        - Skill Level: {summary['scores']['skill_level']}
        
        FAULTS DETECTED:
        - Critical: {summary['faults']['critical']}
        - Moderate: {summary['faults']['moderate']}
        
        Provide professional coaching feedback in the required JSON format.
        """

    def _generate_fallback_feedback(
        self,
        fault_data: FaultData,
        scorecard: ScoreCard
    ) -> CoachingFeedback:
        """Safety net to ensure the user gets feedback even if the API fails"""
        logger.info("Generating fallback feedback due to API unavailability.")
        
        # Simple logic to find at least one strength
        strengths = ["Completed a full swing analysis"]
        if scorecard.balance_score > 70: strengths.append("Solid balance maintained")
        
        # Simple logic for improvements from faults
        improvements = [f.description for f in fault_data.critical_faults[:2]]
        if not improvements: improvements = ["Consistency and tempo"]


        drill_recommendations = [
            drills(
                drill_name="Slow-motion swing drill",
                execution_step=[
                    "Take your normal address position.",
                    "Perform the backswing at 50% speed.",
                    "Pause briefly at the top of the swing.",
                    "Complete the downswing smoothly while maintaining balance.",
                    "Repeat for 10–15 swings focusing on tempo."
                ]
            )
        ]

        return CoachingFeedback(
            overall_summary=f"Swing analyzed with a score of {scorecard.overall_score}/100.",
            key_strengths=strengths,
            improvement_areas=improvements,
            coaching_tips=["Practice your swing tempo with a 3:1 ratio."],
            practice_focus=["Tempo and Balance"],
            drill_recommendations=[drill_recommendations]
        )