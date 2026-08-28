import json
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_PATH = BASE_DIR / "data" / "external_data_template.json"
SCENARIO_PATH = (
    BASE_DIR
    / "evaluation"
    / "benchmark"
    / "uc02_scenarios.json"
)




def load_template():
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

def load_scenarios():
    if not SCENARIO_PATH.exists():
        return []

    with open(SCENARIO_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def get_external_sheet(template):
    for sheet in template.get("sheets", []):
        if sheet.get("sheet_name") == "External Data 01":
            return sheet

    return template.get("sheets", [])[0]


def section_to_text(section: dict) -> str:
    guidance = section.get("guidance", {})
    fields = section.get("fields", [])

    guidance_text = ""

    if "question" in guidance:
        guidance_text += f"Question: {guidance['question']}\n"

    if "opening_question" in guidance:
        guidance_text += f"Opening question: {guidance['opening_question']}\n"

    if "questions" in guidance:
        guidance_text += "Questions:\n"
        for q in guidance["questions"]:
            guidance_text += f"- {q}\n"

    if "hint" in guidance:
        guidance_text += f"Hint: {guidance['hint']}\n"

    if "example" in guidance:
        guidance_text += f"Example: {guidance['example']}\n"

    if "assistant_goal" in guidance:
        guidance_text += f"Assistant goal: {guidance['assistant_goal']}\n"

    fields_text = ""

    for field in fields:
        fg = field.get("guidance", {})
        fields_text += f"\nField: {field.get('field_name', 'N/A')}\n"

        if "question" in fg:
            fields_text += f"Question: {fg['question']}\n"

        if "hint" in fg:
            fields_text += f"Hint: {fg['hint']}\n"

        if "example" in fg:
            fields_text += f"Example: {fg['example']}\n"

    return f"""
Section: {section.get("section", "N/A")}
Field type: {section.get("field_type", "N/A")}
Description: {section.get("description", "N/A")}
Character limit: {section.get("character_limit", "N/A")}

Guidance:
{guidance_text}

Fields:
{fields_text}
"""


def build_template_guidance(sheet: dict, selected_section_name: str) -> str:
    sections = sheet.get("sections", [])

    if selected_section_name != "All External Data sections":
        sections = [
            s for s in sections
            if s.get("section") == selected_section_name
        ]

    return "\n\n---\n\n".join(section_to_text(section) for section in sections)


def build_param_text(parameters: dict) -> str:
    relevant_keys = [
        "usage_in_spe",
        "yes_no",
        "protection_types",
        "data_state",
        "frequency_of_provision",
        "dataset_format",
        "rare_treatment_methods",
        "risk_types",
        "protection_legal_basis",
        "vulnerable_data_subjects",
        "data_usage_modes",
        "pid_protection_methods",
        "rare_value_protection_methods",
        "sensitive_data_protection_methods"
    ]

    text = ""

    for key in relevant_keys:
        values = parameters.get(key)

        if values:
            text += f"{key}: {', '.join(values)}\n"

    return text