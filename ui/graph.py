from typing import TypedDict, Literal
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt, Command
from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain.chat_models import init_chat_model
import geopandas as gpd
import random
from langgraph.checkpoint.memory import InMemorySaver
from schemas import RelevanceClassification, InputClassification, HouseholdInfo, ValidationResponse
import logging
import json
import os
from rag import answer_with_llm, retrieve_documents, setup_rag
from geopy.geocoders import Nominatim

# from rag import rag_answer
# from rag import query_faqs

class AgentState(TypedDict):
    message_content: str
    message_id: str

    # Classification result
    relevance_classification: RelevanceClassification | None #Whether or not input is relevant to chatbot
    classification: InputClassification | None
    
    # Household information
    household_info: HouseholdInfo | None 
    user_location: str | None

    # Shelter placement for shelter placement request
    shelter_placement: str
    shelter_address: str
    
    # Retries for each household info field
    retries: dict[str, int]
    next_prompt: str | None

    # Generated content
    response: str | None
    messages: list[str] | None


def read_input(state: AgentState) -> Command[Literal["classify_relevance"]]:
    """Extract and parse user input content"""
    #Randomly assign a location inside bbox
    return Command(
        update={"messages": [HumanMessage(content=state['message_content'])], "user_location": state['user_location']},
        goto="classify_relevance"
    )

def classify_relevance(state: AgentState) -> Command[Literal["classify_request", "exit_not_relevant"]]:
    structured_llm = llm.with_structured_output(RelevanceClassification)
    classification_prompt = f"""
    Analyze the user's input and determine if they are asking for information related to a disaster.
    
    Criteria:
    - Relevant: The input asks about disaster-related information.
    - Not Relevant: The input does not ask about disaster-related information.

    Some input may be vague or ambiguous; in such cases, err on the side of relevance.
    If the input could potentially relate to disaster preparedness or response, classify it as relevant.
    For example, classify the following as relevant:
    - Where should I go?
    - How do I get reimbursed?
    Here are examples that are not relevant:
    - What is the top selling album?
    - Tell me a joke.
    Message Content: {state['message_content']}
    
    Output:
    - Return True if the input is relevant.
    - Return False if the input is not relevant.
    """
    classification = structured_llm.invoke(classification_prompt)
    logger.info(f"This is the relevance classification: {classification}")
    if classification.relevant:
        goto = "classify_request"
    else:
        goto = "exit_not_relevant"

    return Command(
        update={"classification": classification},
        goto=goto
    )
    
def classify_request(state: AgentState) -> Command[Literal["human_review", "event_information", "shelter_information", "shelter_request", "respond"]]:
    """Use LLM to classify messagent intent, then route accordingly"""

    # Create structured LLM that returns InpuytClassification dict
    structured_llm = llm.with_structured_output(InputClassification)
    classification_prompt = f"""
    Analyze the user's input and categorize it based on the provided categories.

    Message Content: {state['message_content']}

    Categorize the message content into one of the following categories:
    - "Emergency support contact information"
    - "Event information"
    - "Shelter information"
    - "Requesting shelter placement"
    - "None of these categories"

    Shelter information includes details about shelter locations, availability, and amenities.
    Event information includes updates about the disaster event, such as severity, affected areas, and timelines. It also includes informaiton about recovery efforts, resources, and assistance such as reimbursements.
    Emergency support contact information includes requests for emergency services or helplines.
    Requesting shelter placement involves asking for assistance in finding or being assigned to a shelter.
    Between shelter information and shelter placement:
    - Shelter information is general information about shelters.
    - Shelter placement is a request for help in being assigned to a shelter.
    Some example of requests for shelter placement are:
        -"Where can I go?"
        -"What shelter should I go to?"
        -"I need a place to stay"
        -"Can you help me find a shelter?"
    Additionally, determine the language the user is speaking.

    Output:
    - Return the category that best fits the message content.
    - Identify the language of the user's input.
    """
    # Get structured response directly as dict
    classification = structured_llm.invoke(classification_prompt)
    logger.info(f"This is the input classification: {classification}")
    # Determine next node based on classification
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

    # Store classification as a single dict in state
    return Command(
        update={"classification": classification},
        goto=goto
    )

def human_review(state: AgentState) -> Command[Literal["respond"]]:
    """A human is neeeded to review the request"""

    return Command(
        update={"message_content": "Your request has been flagged for human review. A representative will get back to you shortly."},  
        goto="respond"
    )


def event_information(state: AgentState) -> Command[Literal["respond"]]:
    """Search database for information relevant to the disaster"""
    
    query = state["message_content"]
    # vector_store = setup_rag()
    # relevant_docs = retrieve_documents(vector_store, query)

    # # # Step 3: Use the LLM to answer the question
    # answer, sources = answer_with_llm(relevant_docs, query)
    # state | {"message_content": f"Answer: {answer}\n\nSources: {', '.join(sources)}"
    # Commenting out RAG for now since didn't upload pdfs
    return Command(
        update={"message_content": "Routed to event information. (RAG functionality is currently disabled)."}, 
        goto="respond"
    )



def shelter_information(state: AgentState) -> Command[Literal["respond"]]:
    """Search database for general shelter information"""
    
    return Command(
        update={"message_content": "Routed to shelter information."}, 
        goto="respond"
    )


def shelter_request(state: AgentState) -> Command[Literal["shelter_intermediate", "retry"]]:
    """Process request for a shelter placement. Gather user info and when completed, route user info to the state estimation model"""
    extract_prompt = ChatPromptTemplate.from_messages([
        ("system", """
            Extract following information from the user's input. The information to extract includes:
            - Number of people in the household. For example, 3 people in household would be Household_Three_people.
            - Ages of household members. Catergorize into the appropriate group. 15 would be 'Age_5_to_17', 30 would be 'Age_30_to_39', etc.
            - Any disabilities
            - Any medical needs
            - Transportation availability
            - Pets
            Do not invent ages, disabilities or other charactieristics.
            Let the fields be empty if the information is not present in the user's input.
            Differentiate between no and none.
            If a field cannot be extracted from the text, set its value to 'none'—do not guess.
            If the user says 'I do not have any pets', set pets to 'no'. 
            """
         ),
        ("human", "{input}")
    ])
    structured_llm = llm.with_structured_output(HouseholdInfo)
    extracted_info: HouseholdInfo = structured_llm.invoke(extract_prompt.format_messages(input=state["message_content"]))
    logger.info(f"state: {state['message_content']}")
    logger.info(f"this is extracted info {extracted_info}")
    if "household_info" not in state:
        # Initialize the household_info in state using the extracted information
        state["household_info"] = HouseholdInfo.model_validate(extracted_info)
    else:
        fresh_info = HouseholdInfo.model_validate(extracted_info)
        logger.info(f"This is fresh info: {fresh_info}")
        for field in HouseholdInfo.model_fields:
            new_val = getattr(fresh_info, field)
            
            current_val = getattr(state["household_info"], field)
            logger.info(f"This is field: {field}, current val: {current_val}, new val: {new_val}")
            # Update the field in state if the new value is not None and the current value is None
            if new_val is not None and current_val == []:
                # If the current value is None, directly set the new value
                setattr(state["household_info"], field, new_val)
    logger.info(f"FIELDS: {list(HouseholdInfo.model_fields.keys())}")
    FIELDS = list(HouseholdInfo.model_fields.keys())
    if "retries" not in state:
        state["retries"] = {field: 0 for field in FIELDS}
    logger.info(f"This is household info at shelter request: {state['household_info']}")
    if any(getattr(state["household_info"], field) == [] for field in FIELDS):
         return Command(
            update=state,  
            goto="retry"
        )
    return Command(
        update=state,  
        goto="shelter_intermediate"
    )

def retry(state: AgentState) -> Command[Literal["shelter_request"]]:
    """Figure out what user information is missing"""
    logger.info("at retry node")

    validate_prompt = ChatPromptTemplate.from_messages([
    ("system",
        "Your task is to validate the extracted household info. "
        "The fields must be number of people in the household, their ages, if anyone has a disability, medical needs, whether or not they have transportation, and pets. "
        "If any field is missing or invalid, generate a user‑facing question that requests exactly the missing fields. "
        "First, ask how many people are in the household if that info is missing."
        "Do not ask about fields already valid. "
        "Respond with the following:\n"
        "prompt: <your prompt here>\n"
        "fields_found: <list of booleans indicating which fields were found>"),
        ("human", "{info}")
    ])
    msg = state["household_info"].model_dump() if state["household_info"] else {}
    structured_llm = llm.with_structured_output(ValidationResponse)
    result: ValidationResponse = structured_llm.invoke(
        validate_prompt.format_messages(info=str(msg))
    )
    for result_field, found in result.fields_found.model_dump().items():
        if not found:
            state["retries"][result_field] += 1
    state["message_content"] = interrupt(f"{result.prompt}")
    state["llm_prompt"] = result.prompt
    return Command(
        update=state,  # Store the prompt for debugging or further use
        goto="shelter_request"
    )


def shelter_intermediate(state: AgentState) -> Command[Literal["respond"]]:
    """Model that returns where to route the user"""
    household_info_json = state["household_info"].model_dump() if state["household_info"] else {}
    household_info_json['user_location'] = state.get('user_location', 'Unknown')
    def simplify_json(input_json):
        simplified_json = {}
        
        for key, value in input_json.items():
            if isinstance(value, list) and all(isinstance(item, dict) for item in value):
                # If the value is a list of dictionaries, extract all values from each dictionary
                simplified_json[key] = [v for item in value for v in item.values()]
            else:
                # Otherwise, keep the value as is
                simplified_json[key] = value
        
        return simplified_json
    flattened_household_info = simplify_json(household_info_json)
    logger.info(f"This is flattened household info in shelter assignment: {flattened_household_info}")
    # Return random shelter placement
    settings = json.load(open("settings.json"))["data"]
    shelters_path = settings["shelters_path"]
    shelters_gdf = gpd.read_parquet(shelters_path)
    shelter = random.choice(shelters_gdf.Name)
    lat = shelters_gdf[shelters_gdf["Name"]==shelter]["latitude"]
    lon = shelters_gdf[shelters_gdf["Name"]==shelter]["longitude"]
    geolocator = Nominatim(user_agent="geo_app")
    location = geolocator.reverse(f"{lat.iloc[0]}, {lon.iloc[0]}")
    # TODO: Uncomment when funcition is implemented
    # shelter = shelter_assignment(household_info_json)
    return Command(
        update={"shelter_placement": shelter, "shelter_coordinates": [lat, lon], "shelter_address": location.address if location else "Unknown address"},  
        goto="respond"
    )


def respond(state: AgentState) -> Command[Literal[END]]:
    """Generate response using context and route based on quality"""

    classification = state.get('classification', {})
    logger.info(f"This is household info in respond: {state.get('household_info')}")

    # Format context from raw state data on-demand
    context_sections = []

    if state.get('shelter_placement'):
        context_sections.append(f"Shelter placement: {state['shelter_placement']} shelter address is {state.get('shelter_address', 'Unknown address')}.")

    # Build the prompt with formatted context
    prompt = f"""
    Respond to the user based on their input:
    {state['message_content']}

    Classification: {classification.category}

    If the user is requesting a shelter placement, provide the following information:
    {chr(10).join(context_sections)}

    Guidelines:
    - Maintain a professional and helpful tone.
    - Address their specific concern directly and clearly.
    """

    response = llm.invoke(prompt)

    return Command(
        update={"response": response.content},  # Store only the raw response
        goto=END
    )


def exit_not_relevant(state: AgentState) -> Command[Literal[END]]:
    return Command(
        update={"response": "Your query is not relevant to this chatbot. Please ask a disaster-related question."},
        goto=END
    )

def print_graph(workflow, graph_file_path):
    """Function to print mermaid graph diagram"""
    img_bytes = workflow.get_graph().draw_mermaid_png()
    with open(graph_file_path, "wb") as f:
        f.write(img_bytes)
    logger.info("Image has been written to file {graph_file_path}")

def return_graph(workflow, txt_path):
    """Function to return mermaid graph as text"""
    txt_bytes = workflow.get_graph().draw_mermaid() #output is string
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write(txt_bytes)
    print(f"Successfully wrote to {txt_path}")

logger = logging.getLogger(__name__)

settings = json.load(open("settings.json"))["model"]
if settings["model_provider"] == "openai":
    settings["api_key"] = os.environ["OPENAI_API_KEY"]
llm = init_chat_model(
    base_url=settings.get("base_url", {}),
    model_provider=settings["model_provider"],
    model=settings["model_name"],
    client_kwargs=settings.get("client_kwargs", {}),
    api_key = settings.get("api_key", {})
)
# Create the graph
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

# Add only the essential edges
graph.add_edge(START, "read_input")
graph.add_edge("read_input", "classify_relevance")
graph.add_edge("respond", END)

memory = InMemorySaver()
workflow = graph.compile(checkpointer=memory)

# return_graph(workflow, "graph_diagram.txt")
