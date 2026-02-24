from logger import setup_logging
import logging
import gradio as gr
import asyncio  # For async operations
import graph
import uuid
from langgraph.types import Command
import pandas as pd
from map.render import get_center_coordinates, get_base_map, update_map
from generator import generate_user_location

async def run_pipeline(message, chat_history, session_state, user_location, message_num, time_index):
    message_id = f"user_id_{message_num}"
    initial_state = {
        "message_content": message,
        "user_location": user_location,
        "message_id": message_id,
        "time_index": time_index,
        "messages": []
    }

    # Run with a thread_id for persistence
    config = {"configurable": {"thread_id": session_state["thread_id"]}}
    logger.info(f"session state: {session_state}")
    if not session_state["interrupted"]:
        result = await asyncio.to_thread(
            graph.workflow.invoke,
            initial_state,
            config=config,
        )
    else:
        result = await asyncio.to_thread(
            graph.workflow.invoke,
            Command(resume=message),
            config=config,
        )

    if "__interrupt__" in result:
        interrupt_prompt = result["__interrupt__"][0].value
        assistant_message = {"role": "assistant", "content": interrupt_prompt}
        chat_history.append(assistant_message)
        message_num += 1
        session_state["interrupted"] = True
        yield chat_history, None, message_num
        return  # stop further processing for this call

    response = result["response"]
    shelter_placement = result.get("shelter_placement", None)
    logger.info(shelter_placement)
    assistant_message = {"role": "assistant", "content": ""}
    chat_history.append(assistant_message)
    message_num += 1

    # Simulate typing one character at a time
    for character in response:
        assistant_message["content"] += character
        await asyncio.sleep(0.01)  # Non-blocking typing delay
        session_state["interrupted"] = False
        yield chat_history, shelter_placement, message_num

def generate_user_id():
    """Generates a globally unique user ID using UUID4."""
    return str(uuid.uuid4())

def user(user_message, history: list):
    return "", user_message, history + [{"role": "user", "content": user_message}]

def toggle_dropdown(selected_checkboxes):
    if "Demand" in selected_checkboxes:  
        return gr.update(interactive=True) 
    else:
        return gr.update(interactive=False) 

# def enable_slider(selected_checkboxes):
#     if "Flood" in selected_checkboxes or "Demand" in selected_checkboxes:  
#         return gr.update(interactive=True) 
#     else:
#         return gr.update(interactive=False)

setup_logging("logs/app.log")
logger = logging.getLogger(__name__)
user_location = generate_user_location()
user_id = generate_user_id()
logger.info(f"User id: {user_id}")

lookup_table = pd.read_csv("data/demographic_key.csv")
map_center =  get_center_coordinates(user_location)

with open("style.css") as f:
    custom_css = f.read()

with gr.Blocks(title="CrisisChat") as demo:
    gr.HTML(
        """<img src='/gradio_api/file=assets/PNGs/Horizontal/CrisisChat_Logo_Horizontal_Full-Color_RBG.png' alt='CrisisChat Logo' width="300" height="300"/>"""
    )
    
    user_location_state = gr.State(value=user_location)
    logger.info(f"This is the user location: {user_location}")
    shelter_placement_state = gr.State(value=None)
    message_num_state = gr.State(value=0)
    time_index_state = gr.State(value=0)
    raw_msg_state = gr.State(value="")
    session_state = gr.State(value={"thread_id": user_id, "interrupted": False})

    with gr.Row():
        # Main chat interface
        with gr.Tab("Chat"):
            chatbot = gr.Chatbot(show_label=False)
            user_msg_box = gr.Textbox(
                elem_id="chat-textbox",
                show_label=False,
                placeholder="Type a message...",
                submit_btn=True
            )
            clear = gr.ClearButton([user_msg_box, chatbot])

            # Submit button updates chat history and shelter coordinates
            user_msg_box.submit(
                user,
                inputs=[user_msg_box, chatbot],
                outputs=[user_msg_box, raw_msg_state, chatbot],
                queue=False
            ).then(
                run_pipeline,
                inputs=[raw_msg_state, chatbot, session_state, user_location_state, message_num_state, time_index_state],
                outputs=[chatbot, shelter_placement_state, message_num_state],
                queue=True
            )

        # Sidebar for map view        # with gr.Tab("Map", render_children=True):
        with gr.Sidebar(position="right", width=1000):
            gr.Markdown("### Map")
            gr.Markdown("""This map enables you to explore various layers related to the ongoing crisis.
                You can view inputs to the flood model, including population and flood data, as well as predicted demand by age and income group.
                Use the checkboxes to toggle layers on or off, the dropdown menus to select age and income groups, and the slider to navigate through time steps."""
            )
            checkboxes = gr.CheckboxGroup(choices=["Flood", "Population", "Shelters", "Demand"], value=["Population", "Shelters"], label="Select Layers:")
            with gr.Row():
                gr.Markdown("#### Filters")
            with gr.Row():
                with gr.Column():
                    disability_dropdown = gr.Dropdown(
                        choices=['All', 'Disabled', 'Not Disabled'],
                        value="All",
                        label="Select Disability Group",
                        interactive=False
                    )
                with gr.Column():
                    age_dropdown = gr.Dropdown(
                        choices=['All', 'Under 5', '5 to 17', '18 to 39', '40 to 64', '65 and over'],
                        value="All",
                        label="Select Age Group",
                        interactive=False
                    )
                with gr.Column():
                    income_dropdown = gr.Dropdown(
                        choices=['All', '0 to 12499', '12500 to 49999', '50000 to 99999', '100000 to 149999', '150000 and up'],
                        value="All",
                        label="Select Income Group",
                        interactive=False
                    )
                with gr.Column():
                    transportation_dropdown = gr.Dropdown(
                        choices=['All', 'Access to Transportation', 'No Access to Transportation'],
                        value="All",
                        label="Select Transportation Group",
                        interactive=False
                    )
            time_steps = 72
            slider = gr.Slider(
                minimum=1,
                maximum=time_steps,
                step=1,
                value=1,
                visible=True,
                label="Time",
                interactive=True
            )
            def set_time_index_state(time_index):
                return time_index
            slider.release(fn=set_time_index_state, inputs=slider, outputs=time_index_state)

            with gr.Row():
                map_plot = gr.Plot(show_label=False)
            
            def update_ui(selected_layers, shelter_placement_state, disability, income, age, transportation, time_index):
                """Update the map based on checkbox selection and slider value."""
                dropdowns = [disability, income, age, transportation]
                if "Demand" in selected_layers and "All" in dropdowns and not all(option == "All" for option in dropdowns):
                    return gr.update()
                logger.info(f"disability: {disability}, income: {income}, age: {age}, transportation: {transportation}, time_index: {time_index}")
                updated_map = update_map(selected_layers, 
                                        shelter_placement_state,
                                        lookup_table,
                                        user_location, 
                                        time_index, 
                                        disability, 
                                        income, 
                                        age, 
                                        transportation, 
                                        map_center)
                return updated_map
            
            demo.load(get_base_map, inputs=user_location_state, outputs=map_plot)

            # Define common inputs and outputs for update_ui
            common_inputs = [checkboxes, shelter_placement_state, disability_dropdown, income_dropdown, age_dropdown, transportation_dropdown, slider]
            common_outputs = [map_plot]

            # Use a loop for repetitive checkboxes.input calls
            dropdowns = [age_dropdown, income_dropdown, disability_dropdown, transportation_dropdown]
            for dropdown in dropdowns:
                checkboxes.change(toggle_dropdown, inputs=checkboxes, outputs=dropdown)

            # Synchronize checkbox and slider changes
            checkboxes.change(fn=update_ui, inputs=common_inputs, outputs=common_outputs)
            # checkboxes.change(enable_slider, inputs=checkboxes, outputs=slider)

            # Use a loop for repetitive dropdown.input calls
            for dropdown in dropdowns:
                dropdown.change(fn=update_ui, inputs=common_inputs, outputs=common_outputs)

            # Handle slider input
            slider.release(fn=update_ui, inputs=common_inputs, outputs=common_outputs)

            # Handle shelter_placement_state change
            shelter_placement_state.change(update_ui, inputs=common_inputs, outputs=map_plot)
print("Starting Gradio app...")

if __name__ == "__main__":
    demo.launch(
        css=custom_css,
        favicon_path="assets/PNGs/Logomark/CrisisChat_Logomark_Full-Color_RGB.png", 
        allowed_paths=["assets", "assets/PNGs/","assets/PNGs/Logomark/"])  