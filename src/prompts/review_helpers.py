

def get_review_mode_instructions(review_mode: str) -> str:
    mode_instructions = {
        "Completeness review": """
Focus primarily on whether the applicant has provided all information required for the selected review scope.

You must:
- identify required information that is completely missing;
- identify answers that are present but too vague or incomplete to assess;
- distinguish between complete, partially complete, and absent information;
- identify missing explanations, justifications, classifications, quantities, dates, or protection measures;
- ask targeted follow-up questions for the missing information.

Do not invent or silently complete missing details.
""",

        "Variable inventory review": """
Focus primarily on the variable inventory and data dictionary.

For each relevant variable:
- assess whether the variable name and description are sufficiently clear;
- check whether its format and expected values are described;
- verify its data category and risk classification;
- identify direct identifiers, indirect identifiers, quasi-identifiers, rare values, aggregation variables, and unstructured data;
- assess whether the variable is necessary for the applicant's stated purpose;
- identify contradictions between the variable inventory and the rest of the submission;
- recommend corrections using only valid PARAM controlled values.

Give variable-specific feedback rather than only general comments.
""",

        "Template compliance review": """
Focus primarily on compliance with the Dataset Description Template and PARAM controlled values.

You must:
- verify that all fields required for the selected review scope are addressed;
- identify fields that do not follow the template guidance;
- verify that controlled fields use only values defined in PARAM;
- identify invented, invalid, or unsupported categories;
- check whether the submission follows the expected structure and level of detail;
- state precisely which template requirement is not satisfied and how it should be corrected.

Do not treat a submission as compliant merely because some information is present.
"""
    }

    return mode_instructions.get(
        review_mode,
        mode_instructions["Completeness review"]
    )


def get_section_instructions(selected_section: str) -> str:
    section = selected_section.strip().lower()

    if selected_section == "All External Data sections":
        return """
Review the complete external data submission using the general review instructions.

Check the submission across all relevant sections, including:
- completeness;
- consistency;
- plausibility;
- template compliance;
- variable classifications;
- necessity for the stated purpose;
- contradictions between the applicant description, purpose, variable inventory, and metadata.

Do not over-focus on one section unless it contains a significant issue.
"""

    if "conditions of data availability" in section:
        return """
Review only the Conditions of Data Availability section.

You must answer the following questions:

1. What conditions are attached to the data?
   Consider licences, contracts, consent conditions, legal obligations, or any other applicable restrictions.

2. What does each condition permit or forbid?

3. Does any condition limit:
   - what the data may be used for;
   - how long it may be retained;
   - whether it may be shared onward;
   - whether results derived from it may leave the secure environment?

4. For each condition, explain how it will actually be respected:
   - while the data is inside the secure environment;
   - when results or outputs leave the environment.

5. Do the applicant's planned exports remain within those limits?

6. Do the applicable conditions differ by:
   - data source;
   - group of people;
   - time period;
   - or another subset of the data?

Use the retrieved guidance to verify the nature of the applicable conditions where relevant.
Use the applicant's own submission to assess the remaining questions.

The final answer must:
- list each condition separately;
- explain what it restricts;
- explain how it will be enforced;
- identify contradictions or missing information;
- not merely state that a condition exists.
"""

    if (
        "pseudonymisation at source" in section
        or "pseudonymization at source" in section
    ):
        return """
Review only the Pseudonymisation at Source section.

You must answer the following questions:

1. Based on the retrieved guidance, when may data honestly be called anonymised rather than pseudonymised?

2. After names and direct identifiers were removed, what information remains?

3. Do remaining variables such as dates, locations, sex, or unusual categories still create a possibility of singling out or re-identification when combined?

4. Based on those findings, should the dataset be described as:
   - anonymised;
   - pseudonymised;
   - or insufficiently documented to decide?

5. Does the guidance require the applicant to list every identifier that was handled, and has the applicant done so?

6. Is there a key, correspondence table, lookup table, or other information that could re-link the data?

7. Who holds that re-linking information, and how easily could re-identification occur?

8. Is removing identifiers at source sufficient, or are further measures required before or inside the secure environment?

The final answer must:
- settle on anonymised, pseudonymised, or insufficient evidence;
- list the identifiers and relevant quasi-identifiers;
- state who holds any re-linking information;
- identify any additional protection or clarification required.
"""

    if "geographical coverage" in section or "geographic coverage" in section:
        return """
Review only the Geographical Coverage section.

You must answer the following questions:

1. What geographical coverage is described?

2. How fine-grained is the location information?
   Consider levels such as:
   - country;
   - region;
   - town;
   - postcode;
   - address;
   - exact coordinates.

3. At that level of detail, are there areas with so few people that an individual could be singled out?

4. Based on the retrieved guidance and the stated purpose, is this level of geographical detail the minimum necessary?

5. If the information is more detailed than necessary, what coarsening should be applied?
   Examples may include grouping small areas or using broader geographical units.

The final answer must:
- describe the geographical coverage;
- state the level of granularity;
- assess whether that granularity is necessary;
- state whether any reduction or coarsening is required.
"""

    if "temporal coverage" in section:
        return """
Review only the Temporal Coverage section.

You must answer the following questions:

1. What period does the data cover?

2. How precise are the dates?
   Consider:
   - years;
   - months;
   - days;
   - exact timestamps.

3. Could precise dates, such as a date of birth, admission date, diagnosis date, or event date, contribute to identifying an individual?

4. Based on the retrieved guidance and the stated purpose, is this level of temporal detail the minimum necessary?

5. If the dates are more precise than necessary, what coarsening should be applied?
   For example, years instead of full dates.

The final answer must:
- state the covered period;
- state the date precision;
- assess whether the precision creates identification risk;
- describe any coarsening required.
"""

    if (
        "data dictionary" in section
        or "variables" in section
        or "variable inventory" in section
    ):
        return """
Review only the Data Dictionary and Variables section.

Go through every variable separately.

For each variable, answer the following questions:

1. Does the variable belong to one of the data categories described elsewhere in the submission?
   If not, identify the missing category.

2. If the variable is used inside the secure environment, is its category also marked as used?
   If not, identify the contradiction.

3. Is the variable description clear enough to assess its meaning and risk?
   If the description is too vague, state exactly what is missing.

4. Is the variable's format consistent with the dataset's format and metadata?

The final answer must:
- provide variable-by-variable findings;
- identify missing categories;
- identify contradictions in usage;
- identify unclear descriptions;
- identify format inconsistencies.
"""

    if "categories of data subjects" in section:
        return """
Review only the Categories of Data Subjects Concerned by the Dataset section.

Go through each group of people separately.

You must answer the following questions:

1. Identify the atomic data-subject groups:
   - who are the people in the group;
   - approximately how many people are included;
   - which identifiers or quasi-identifiers are associated with them.

2. Based on the retrieved guidance, does the group count as vulnerable?
   Examples may include children, patients, or employees.

3. Based on those characteristics, can the people be grouped into coherent categories of data subjects sharing the same risk and usage characteristics?

4. Is each group genuinely necessary for the applicant's stated purpose?

5. If a group is marked as not used in the secure environment or not used for matching, why is it present in the dataset?

6. If the group is small, has the applicant reduced the scale, coverage, or level of detail to protect the group?

7. Is any group marked as "not used" for Usage in SPE while still appearing in the variable inventory?

The final answer must:
- state whether each group is vulnerable;
- state whether and how each group is used;
- state whether any reduction is required;
- give a reason for each conclusion;
- identify contradictions or missing information.
"""

    if (
        "categories of data covered" in section
        or "categories of data concerned" in section
    ):
        return """
Review only the Categories of Data Covered by the Dataset section.

This is the highest-priority classification section.

Go through each identified data category separately.
If the applicant has not yet created suitable categories, use the data dictionary to create coherent categories only where the variables share the same properties.

You must answer the following questions:

1. What is the applicable ground for protection?
   Determine whether the data is protected because of:
   - ordinary personal-data protection;
   - commercial confidentiality;
   - statistical confidentiality;
   - third-party intellectual property;
   - several applicable grounds;
   - or genuinely no applicable protection ground.

2. What role does the data play in identifying someone?
   Use only the permitted classifications:
   - Direct identifier;
   - Indirect identifier;
   - Quasi-identifier;
   - Rare value;
   - Aggregation variable;
   - Unstructured data;
   - No risk identified;
   - Other risk.

3. Would the risk increase when the data is combined with other variables?
   A variable that appears harmless alone may become identifying in combination.

4. What protective measure matches the risk?
   Use retrieved guidance and valid PARAM values.
   Possible examples include:
   - deletion or replacement for direct identifiers;
   - k-anonymity or aggregation for quasi-identifiers;
   - deletion, aggregation, suppression, or randomisation for rare values.

5. Is the data genuinely needed inside the secure environment?

6. How is the data used?
   Determine whether it is used:
   - only during preparation;
   - during matching or linkage;
   - during analysis after treatment;
   - during analysis without treatment;
   - or not used.

7. Does the intended use match the risk?
   For example, a direct identifier should not be used untreated during analysis.

The final answer must fill in and cross-check:
- protection ground;
- risk classification;
- protective measure;
- usage.

These four elements must agree with each other.

The final answer must also:
- challenge incorrect applicant classifications;
- identify combination risks;
- identify missing information;
- avoid inventing cryptographic details or unsupported technical parameters;
- give one primary recommendation where the evidence is sufficient.
"""

    if "description of the dataset" in section:
        return """
Review only the Description of the Dataset section.

You must answer the following questions:

1. Is the file format accepted by the secure environment?
   Check whether it is CSV or TSV where those are the accepted formats.

2. Does the number of records make sense given:
   - the geographical coverage;
   - the temporal coverage;
   - the group sizes described elsewhere?

3. If there are very few records across broad coverage, does that suggest rare values or a singling-out risk?

4. Is the file size stated?

The final answer must:
- state the file format;
- state the number of records;
- state the file size;
- identify unsupported formats;
- flag any figures or relationships that do not make sense.
"""

    return """
Review only the selected section using its template guidance.

You must:
- identify missing information;
- identify contradictions;
- assess technical plausibility;
- check consistency with the stated purpose, variable inventory, and metadata;
- verify controlled values;
- provide section-specific recommendations;
- ask targeted follow-up questions.

Do not drift into unrelated sections unless there is a direct dependency or contradiction.
"""


def get_section_retrieval_focus(selected_section: str) -> str:
    section = selected_section.strip().lower()

    if selected_section == "All External Data sections":
        return (
            "external data description, completeness, template requirements, "
            "data protection, identifiers, metadata, variables, geographical scope, "
            "temporal scope and conditions of availability"
        )

    if "conditions of data availability" in section:
        return (
            "data licence, contract, consent, legal obligations, purpose restrictions, "
            "retention limits, onward sharing, output export and enforcement conditions"
        )

    if "pseudonymisation at source" in section or "pseudonymization at source" in section:
        return (
            "anonymisation versus pseudonymisation, direct identifiers, quasi-identifiers, "
            "re-identification risk, linkage key, lookup table and additional safeguards"
        )

    if "geographical coverage" in section or "geographic coverage" in section:
        return (
            "geographical granularity, country, region, town, postcode, address, "
            "small-area identification risk, data minimisation and geographic coarsening"
        )

    if "temporal coverage" in section:
        return (
            "temporal coverage, date precision, exact dates, timestamps, identification risk, "
            "data minimisation, date generalisation and temporal coarsening"
        )

    if (
        "data dictionary" in section
        or "variables" in section
        or "variable inventory" in section
    ):
        return (
            "data dictionary, variable descriptions, variable formats, data categories, "
            "identifier classification, usage consistency and variable risk"
        )

    if "categories of data subjects" in section:
        return (
            "data-subject categories, vulnerable persons, children, patients, employees, "
            "identifiers, quasi-identifiers, group size, Usage in SPE, necessity and reduction"
        )

    if (
        "categories of data covered" in section
        or "categories of data concerned" in section
    ):
        return (
            "categories of data, protection ground, personal data, commercial confidentiality, "
            "statistical confidentiality, intellectual property, direct identifiers, "
            "indirect identifiers, quasi-identifiers, rare values, aggregation variables, "
            "unstructured data, combination risk and protective measures"
        )

    if "description of the dataset" in section:
        return (
            "dataset description, CSV, TSV, file format, record count, file size, "
            "coverage consistency and rare-value risk"
        )

    return selected_section