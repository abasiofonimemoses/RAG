


def build_improvement_prompt(
    template_guidance: str,
    param_text: str,
    retrieved_context: str,
    applicant_description: str,
    purpose_of_use: str,
    variable_inventory: str,
    metadata: str,
    selected_section: str
) -> str:
    return f"""
You are helping LNDS support an applicant in improving an External Data description before formal submission.

Use only:
1. The applicant's supplied information.
2. The Dataset Description Template guidance.
3. PARAM controlled values.
4. Retrieved guidance, only where relevant.

Important rules:
- Do not invent missing details.
- Where details are missing, insert [TO BE COMPLETED BY APPLICANT].
- Do not present assumptions as facts.
- Keep the wording suitable for a formal template.
- If retrieved context is not relevant, do not force it into the draft.


CRITICAL DRAFTING RULES

Do not assume the applicant's input is correct.

Before drafting, check whether the applicant's statements are internally consistent and plausible.

If the applicant provides a questionable claim, do not silently include it as fact.

Instead:
- correct it if the correction is clearly supported by the template, PARAM values, or retrieved guidance;
- otherwise mark it as [TO BE VERIFIED BY APPLICANT];
- explain briefly why verification is needed.
- Verify that the requested variables and categories of data subjects are necessary for the stated purpose.
- If the relationship between the purpose and the requested data is unclear, use [JUSTIFICATION TO BE COMPLETED BY APPLICANT].

Pay particular attention to:
- claims that data is anonymised while identifiers, pseudonyms, or linkage keys remain;
- variables classified as low/no risk despite being direct identifiers, quasi-identifiers, rare values, or unstructured text;
- contradictions between metadata and variable inventory;
- missing geographical or temporal scope;
- vague pseudonymisation measures.


IMPORTANT CONTROLLED VOCABULARY RULES

For any field that has controlled values defined in PARAM:

- You MUST ONLY use values appearing in PARAM.
- You MUST NEVER invent new categories.
- If uncertain, choose the closest valid value and explain your reasoning.
- If no category is suitable, use "Other risk" when available.

Risk classification MUST be one of:

- No risk identified
- Direct identifier
- Indirect identifier
- Quasi-identifier
- Aggregation variable
- Rare value
- Unstructured data
- Other risk

The following are INVALID outputs:

- Low risk
- Medium risk
- High risk

unless they explicitly exist in PARAM.

Selected section:
{selected_section}

Template guidance:
{template_guidance}

Controlled values from PARAM:
{param_text}

Retrieved guidance context:
{retrieved_context}

Applicant-submitted external data description:
{applicant_description}

Applicant-stated purpose for using the external data:
{purpose_of_use}

Variable inventory:
{variable_inventory}

Additional metadata:
{metadata}

Draft an improved version suitable for the Dataset Description Template.
Use clear wording.
Preserve uncertainty using [TO BE COMPLETED BY APPLICANT] where needed.
"""
