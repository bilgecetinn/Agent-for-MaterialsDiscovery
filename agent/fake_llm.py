"""A scripted stand-in for an LLM, so the whole pipeline can be tested offline.

Use it with LLM_PROVIDER=fake. It does not think: it returns fixed answers.
"""
from langchain_core.messages import AIMessage


class FakeLLM:
    def __init__(self):
        self.pi_turns = 0

    def invoke(self, messages):
        system = messages[0][1] if isinstance(messages[0], tuple) else messages[0].content
        if system.startswith("Summarise"):
            return AIMessage('{"composition": "Li0.33La0.56TiO3", "substitution": null, "synthesis": "solid state",'
                             ' "conductivity_S_cm": null, "temperature_C": null, "single_phase": true,'
                             ' "lattice_parameter_A": null, "impurity_phases": null, "key_finding": "test summary"}')
        if "Principal Investigator" in system:
            self.pi_turns += 1
            end = "CONTINUE" if self.pi_turns == 1 else "FINAL_ANSWER"
            check = "XRD literature check: not found in the summaries (test).\n" if self.pi_turns == 1 else ""
            return AIMessage(
                check + "Trend: A-site vacancies help Li transport [test].\n```json\n"
                '{"candidates": [{"formula": "Li0.35La0.55Ti0.95Al0.05O3", "reason": "Al on the B site [test]"},'
                ' {"formula": "Li0.3La0.5Sr0.1TiO3", "reason": "Sr widens the lattice [test]"},'
                ' {"formula": "Li0.3La0.6CoO3", "reason": "test of a failing candidate"}]}\n```\n' + end)
        if system.startswith("You are the XRD Analyst"):
            return AIMessage("Phases: mainly perovskite (test). One weak extra peak.\n"
                             "PI, please check against the literature:\n- Is rutile TiO2 a reported impurity?")
        return AIMessage("Li0.35La0.55Ti0.95Al0.05O3: KEEP. Li0.3La0.5Sr0.1TiO3: KEEP. "
                         "Li0.3La0.6CoO3: DROP, Co is not an allowed element.")
