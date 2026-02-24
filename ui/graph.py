from __future__ import annotations

import json
import logging
import os
import random
from typing import Literal, TypedDict

import geopandas as gpd
from geopy.geocoders import Nominatim
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from shelter_assignment import shelter_assignment

from schemas import HouseholdInfo, InputClassification, RelevanceClassification

# ------------------------------------------------------------------------------
# Constants
# ------------------------------------------------------------------------------

MAX_RETRIES_PER_FIELD = 5

FIELDS = [
    "num_people_in_household",
    "age",
    "disability",
    "medical_need",
    "transportation",
    "pets",
]
LIST_FIELDS = ["age", "disability", "medical_need", "transportation", "pets"]

FIELD_ORDER = ["num_people_in_household", "age", "disability", "medical_need", "transportation", "pets"]

# ------------------------------------------------------------------------------
# State
# ------------------------------------------------------------------------------


class AgentState(TypedDict):
    message_content: str
    message_id: str

    relevance_classification: RelevanceClassification | None
    classification: InputClassification | None

    household_info: HouseholdInfo | None
    user_location: str | None

    shelter_placement: str
    shelter_address: str

    retries: dict[str, int]
    next_prompt: str | None

    response: str | None
    messages: list[str] | None

    time_index: int | None


# ------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------


def is_missing(hh: HouseholdInfo | None, field: str) -> bool:
    if hh is None:
        return True
    if field == "num_people_in_household":
        return hh.num_people_in_household is None
    val = getattr(hh, field, None)
    return val is None or val == []


def merge_household_info(existing: HouseholdInfo | None, fresh: HouseholdInfo) -> HouseholdInfo:
    """Merge without inventing, overwriting, or appending lists."""
    if existing is None:
        return HouseholdInfo.model_validate(fresh)

    if existing.num_people_in_household is None and fresh.num_people_in_household is not None:
        existing.num_people_in_household = fresh.num_people_in_household

    for f in LIST_FIELDS:
        cur = getattr(existing, f, None)
        new = getattr(fresh, f, None)
        if (cur is None or cur == []) and (new is not None and new != []):
            setattr(existing, f, new)

    return existing


def ensure_retries(state: AgentState) -> None:
    if "retries" not in state or state["retries"] is None:
        state["retries"] = {f: 0 for f in FIELDS}
        return
    for f in FIELDS:
        state["retries"].setdefault(f, 0)


def ensure_household_info(state: AgentState) -> None:
    if state.get("household_info") is None:
        state["household_info"] = HouseholdInfo(
            num_people_in_household=None,
            age=[],
            disability=[],
            medical_need=[],
            transportation=[],
            pets=[],
        )


def get_latest_user_text(state: AgentState) -> str:
    """
    Your resume path does NOT re-run read_input.
    The resume user reply comes in via state["message_content"].
    We append it to messages to keep history consistent.

    Also guard against accidentally re-processing our own reprompt.
    """
    candidate = (state.get("message_content") or "").strip()
    last_prompt = (state.get("next_prompt") or "").strip()

    if candidate and last_prompt and candidate == last_prompt:
        # If we somehow got our own prompt back, fall back to last human message.
        msgs = state.get("messages") or []
        for m in reversed(msgs):
            if isinstance(m, HumanMessage):
                return m.content
        return ""

    if candidate:
        msgs = state.get("messages") or []
        if not (msgs and isinstance(msgs[-1], HumanMessage) and msgs[-1].content.strip() == candidate):
            state["messages"] = msgs + [HumanMessage(content=candidate)]
        return candidate

    msgs = state.get("messages") or []
    for m in reversed(msgs):
        if isinstance(m, HumanMessage):
            return m.content
    return ""


def build_dynamic_reprompt(llm, eligible_fields: list[str], retries: dict[str, int]) -> str:
    eligible_fields = [f for f in FIELD_ORDER if f in eligible_fields]
    attempts = {f: retries.get(f, 0) for f in eligible_fields}

    prompt = f"""
    You are helping a person affected by a disaster and need missing household details to recommend a shelter.

    Write ONE short message to the user.

    Rules:
    - Ask ONLY about these items: {eligible_fields}
    - Do not ask about anything else.
    - Be calm, supportive, and concise.
    - Use natural variation (do not always phrase the same way).
    - Prefer bullet points if more than 1 item.
    - Do NOT mention the word "schema" or "fields".
    - Do NOT mention retries explicitly.

    Attempt counts (for your context only): {attempts}

    Ask style:
    - num_people_in_household: number of people in household
    - age: ages or age ranges for each person
    - disability: yes/no and which type if yes
    - medical_need: yes/no
    - transportation: access to a vehicle yes/no
    - pets: pets yes/no

    Return only the message text.
    """
    return llm.invoke(prompt).content.strip()


# ------------------------------------------------------------------------------
# Prompts
# ------------------------------------------------------------------------------

RELEVANCE_PROMPT = """
Analyze the user's input and determine if they are asking for information related to a disaster.

Criteria:
- Relevant: The input asks about disaster-related information.
- Not Relevant: The input does not ask about disaster-related information.

Some input may be vague or ambiguous; in such cases, err on the side of relevance.
Message Content: {message}

Output:
- Return True if the input is relevant.
- Return False if the input is not relevant.
"""

REQUEST_CLASSIFICATION_PROMPT = """
Analyze the user's input and categorize it based on the provided categories.

Message Content: {message}

Categories:
- "Emergency support contact information"
- "Event information"
- "Shelter information"
- "Requesting shelter placement"
- "None of these categories"

Output:
- Return the category that best fits the message content.
- Identify the language of the user's input.
"""

EXTRACT_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
You extract household information from the user's message to support shelter placement.

Return ONLY information explicitly stated by the user. Do NOT guess.

Output must match HouseholdInfo schema:
- num_people_in_household: integer or null
- age, disability, medical_need, transportation, pets: lists (use [] if unknown)

Rules:
1) If user gives household size N AND gives ages, output exactly N age entries.
2) Convert numeric ages into these categories: Under 5, 5-17, 18-29, 30-39, 40-49, 50-64, 65+
3) "no disability" => disability=["No_disability"]
4) "no medical needs" => medical_need=["no_medical_need"]
5) "no transportation"/"no vehicle" => transportation=["Transportation_No_vehicle_available"]
6) "no pets" => pets=["no_pet"]
7) If not mentioned: null or []
""",
        ),
        ("human", "{input}"),
    ]
)

# ------------------------------------------------------------------------------
# Nodes
# ------------------------------------------------------------------------------


def read_input(state: AgentState) -> Command[Literal["classify_relevance"]]:
    msgs = state.get("messages") or []
    msgs = msgs + [HumanMessage(content=state["message_content"])]
    return Command(
        update={
            "messages": msgs,
            "user_location": state.get("user_location"),
            "time_index": state.get("time_index"),
        },
        goto="classify_relevance",
    )


def classify_relevance(state: AgentState) -> Command[Literal["classify_request", "exit_not_relevant"]]:
    structured_llm = llm.with_structured_output(RelevanceClassification)
    classification = structured_llm.invoke(RELEVANCE_PROMPT.format(message=state["message_content"]))

    logger.info(f"Relevance classification: {classification}")
    goto = "classify_request" if classification.relevant else "exit_not_relevant"

    return Command(update={"classification": classification}, goto=goto)


def classify_request(
    state: AgentState,
) -> Command[Literal["human_review", "event_information", "shelter_information", "shelter_request", "respond"]]:
    structured_llm = llm.with_structured_output(InputClassification)
    classification = structured_llm.invoke(REQUEST_CLASSIFICATION_PROMPT.format(message=state["message_content"]))

    logger.info(f"Request classification: {classification}")

    if classification.category == "Emergency support contact information":
        goto = "human_review"
    elif classification.category == "Event information":
        goto = "event_information"
    elif classification.category == "Shelter information":
        goto = "shelter_information"
    elif classification.category == "Requesting shelter placement":
        goto = "shelter_request"
    else:
        goto = "respond"

    return Command(update={"classification": classification}, goto=goto)


def human_review(state: AgentState) -> Command[Literal["respond"]]:
    return Command(
        update={"message_content": "Your request has been flagged for human review. A representative will get back to you shortly."},
        goto="respond",
    )


def event_information(state: AgentState) -> Command[Literal["respond"]]:
    return Command(
        update={"message_content": "Routed to event information. (RAG functionality is currently disabled)."},
        goto="respond",
    )


def shelter_information(state: AgentState) -> Command[Literal["respond"]]:
    return Command(update={"message_content": "Routed to shelter information."}, goto="respond")


def shelter_request(state: AgentState) -> Command[Literal["shelter_intermediate", "retry"]]:
    ensure_retries(state)
    ensure_household_info(state)

    latest_user_text = get_latest_user_text(state)

    structured_llm = llm.with_structured_output(HouseholdInfo)
    fresh_info: HouseholdInfo = structured_llm.invoke(EXTRACT_PROMPT.format_messages(input=latest_user_text))

    logger.info(f"Extract input: {latest_user_text}")
    logger.info(f"Fresh extracted info: {fresh_info}")

    state["household_info"] = merge_household_info(state["household_info"], fresh_info)

    missing = [f for f in FIELDS if is_missing(state["household_info"], f)]
    eligible = [f for f in missing if state["retries"].get(f, 0) < MAX_RETRIES_PER_FIELD]

    logger.info(f"Household info: {state['household_info']}")
    logger.info(f"Missing: {missing}; Eligible: {eligible}; Retries: {state['retries']}")

    return Command(update=state, goto="retry" if eligible else "shelter_intermediate")


def retry(state: AgentState) -> Command[Literal["shelter_request"]]:
    ensure_retries(state)
    ensure_household_info(state)

    hh = state.get("household_info")
    missing = [f for f in FIELDS if is_missing(hh, f)]
    eligible = [f for f in missing if state["retries"].get(f, 0) < MAX_RETRIES_PER_FIELD]

    logger.info(f"Retry missing={missing}, eligible={eligible}, retries={state.get('retries')}")

    if not eligible:
        return Command(update=state, goto="shelter_intermediate")

    for f in eligible:
        state["retries"][f] = state["retries"].get(f, 0) + 1

    reprompt_text = build_dynamic_reprompt(llm, eligible, state["retries"])
    state["next_prompt"] = reprompt_text
    state["message_content"] = interrupt(reprompt_text)

    return Command(update=state, goto="shelter_request")


def shelter_intermediate(state: AgentState) -> Command[Literal["respond"]]:
    household_info_json = state["household_info"].model_dump() if state.get("household_info") else {}
    household_info_json["user_location"] = state.get("user_location", "Unknown")

    DEDUP_FIELDS = {"age", "disability", "medical_need", "transportation", "pets"}

    def _unique_preserve_order(items: list) -> list:
        seen = set()
        out = []
        for x in items:
            if x not in seen:
                seen.add(x)
                out.append(x)
        return out

    def simplify_json(input_json):
        simplified = {}
        for key, value in input_json.items():
            if isinstance(value, list) and all(isinstance(item, dict) for item in value):
                flat = [v for item in value for v in item.values()]
                # dedupe while preserving order
                simplified[key] = _unique_preserve_order(flat)
            elif isinstance(value, list):
                simplified[key] = _unique_preserve_order(value)
            else:
                simplified[key] = value
        return simplified

    assignment_params = simplify_json(household_info_json)
    assignment_params["time_index"] = state.get("time_index", 1)

    logger.info(f"Assignment params: {assignment_params}")

    settings = json.load(open("settings.json"))["data"]
    shelters_gdf = gpd.read_parquet(settings["shelters_path"])
    
    # OPT, currently not being overwritten due to model size
    # shelter  = shelter_assignment(**assignment_params)

    shelter = random.choice(shelters_gdf.Name)
    lat = shelters_gdf[shelters_gdf["Name"] == shelter]["latitude"]
    lon = shelters_gdf[shelters_gdf["Name"] == shelter]["longitude"]

    location = Nominatim(user_agent="geo_app").reverse(f"{lat.iloc[0]}, {lon.iloc[0]}")
    
    return Command(
        update={
            "shelter_placement": shelter,
            "shelter_coordinates": [lat, lon],
            "shelter_address": location.address if location else "Unknown address",
        },
        goto="respond",
    )


def respond(state: AgentState) -> Command[Literal[END]]:
    classification = state.get("classification", None)

    context_sections = []
    if state.get("shelter_placement"):
        context_sections.append(
            f"Shelter placement: {state['shelter_placement']} shelter address is {state.get('shelter_address', 'Unknown address')}."
        )

    prompt = f"""
    Respond to the user based on their input:
    {state['message_content']}

    Classification: {getattr(classification, "category", "")}

    If the user is requesting a shelter placement, provide:
    {chr(10).join(context_sections)}

    Guidelines:
    - Maintain a professional and helpful tone.
    - Address their specific concern directly and clearly.
    """
    response = llm.invoke(prompt)
    return Command(update={"response": response.content}, goto=END)


def exit_not_relevant(state: AgentState) -> Command[Literal[END]]:
    return Command(
        update={"response": "Your query is not relevant to this chatbot. Please ask a disaster-related question."},
        goto=END,
    )


# ------------------------------------------------------------------------------
# Init LLM + Graph
# ------------------------------------------------------------------------------

logger = logging.getLogger(__name__)

settings = json.load(open("settings.json"))["model"]
if settings["model_provider"] == "openai":
    settings["api_key"] = os.environ["OPENAI_API_KEY"]

llm = init_chat_model(
    base_url=settings.get("base_url", {}),
    model_provider=settings["model_provider"],
    model=settings["model_name"],
    client_kwargs=settings.get("client_kwargs", {}),
    api_key=settings.get("api_key", {}),
)

graph = StateGraph(AgentState)

graph.add_node("read_input", read_input)
graph.add_node("classify_relevance", classify_relevance)
graph.add_node("classify_request", classify_request)
graph.add_node("human_review", human_review)
graph.add_node("event_information", event_information)
graph.add_node("shelter_information", shelter_information)
graph.add_node("shelter_request", shelter_request)
graph.add_node("retry", retry)
graph.add_node("shelter_intermediate", shelter_intermediate)
graph.add_node("respond", respond)
graph.add_node("exit_not_relevant", exit_not_relevant)

graph.add_edge(START, "read_input")
graph.add_edge("read_input", "classify_relevance")
graph.add_edge("respond", END)

memory = InMemorySaver()
workflow = graph.compile(checkpointer=memory)