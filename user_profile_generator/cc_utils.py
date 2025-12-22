import geopandas as gpd
import numpy as np
from ollama import Client
from langchain_ollama import ChatOllama
import pandas as pd
import json
import os
from pathlib import Path
import logging

logs_folder = Path("logs")
logs_folder.mkdir(exist_ok=True) 

logging.basicConfig(
    filename="logs/generation.log",  
    level=logging.INFO,  #
    format="%(asctime)s - %(levelname)s - %(message)s",
    filemode="a" 
)
def response_to_df(response, prompt, existing_df=None):
    """
    Adds a row to an existing DataFrame based on the response, or creates a new DataFrame if none is provided.

    Parameters:
        response (object): The response object containing the data to be added. Assumes attributes can be accessed directly.
        prompt (str): The prompt associated with the response.
        existing_df (DataFrame, optional): An existing DataFrame to which the row will be added. If None, a new DataFrame will be created.

    Returns:
        DataFrame: The updated or newly created DataFrame containing the response data.
    """
    try:
        logging.info("Starting to process the response to create or update the DataFrame.")

        # Extract relevant fields from the response object
        content = getattr(response, "content", "")
        response_metadata = getattr(response, "response_metadata", {})
        usage_metadata = getattr(response, "usage_metadata", {})
        response_id = getattr(response, "id", "")
        
        logging.debug(f"Extracted response content: {content}")
        logging.debug(f"Extracted response metadata: {response_metadata}")
        logging.debug(f"Extracted usage metadata: {usage_metadata}")
        logging.debug(f"Extracted response ID: {response_id}")

        # Flatten metadata for easier storage
        metadata_flat = {**response_metadata, **usage_metadata}
        
        # Create a dictionary representing the row to be added
        row_data = {
            "id": response_id,
            "prompt": prompt,
            "content": content,
            **metadata_flat
        }
        
        logging.debug(f"Row data to be added: {row_data}")

        # Convert the row data into a DataFrame
        new_row_df = pd.DataFrame([row_data])
        
        # If an existing DataFrame is provided, append the new row
        if existing_df is not None:
            updated_df = pd.concat([existing_df, new_row_df], ignore_index=True)
            logging.info("Row successfully added to the existing DataFrame.")
        else:
            # If no existing DataFrame is provided, use the new row as the DataFrame
            updated_df = new_row_df
            logging.info("Created a new DataFrame with the response data.")
        
        return updated_df

    except Exception as e:
        logging.error(f"An error occurred while processing the response: {e}")
        raise

def configure_proxy_settings():
    """
    Ensures proxy settings are correctly configured for Ollama.
    """
    if 'no_proxy' not in os.environ.keys():
        os.environ['no_proxy'] = 'localhost,.llgrid.ll.mit.edu'
    if 'localhost' not in os.environ['no_proxy']:
        os.environ['no_proxy'] = os.environ['no_proxy'] + ',localhost'
    if '.llgrid.ll.mit.edu' not in os.environ['no_proxy']:
        os.environ['no_proxy'] = os.environ['no_proxy'] + ',.llgrid.ll.mit.edu'


def list_ollama_models(ollama_host: Union[str, List[str]]):
    """
    Lists all available Ollama models.

    Args:
        ollama_host (Union[str, List[str]]): The Ollama host(s) to query for models.
    """
    try:
        if isinstance(ollama_host, str):
            ollama_client = Client(host=ollama_host)
        else:
            ollama_client = Client(host=ollama_host[0])
        print('Ollama models:')
        [print(f'ollama/{x["model"]}') for x in ollama_client.list()['models']]
    except ImportError:
        logging.warning('Ollama SDK is not installed. Please install it to use Ollama models.')
    except Exception as e:
        logging.warning(f'Encountered an exception while listing Ollama models: {e}')
        logging.warning(f'Unable to load Ollama models from {ollama_host} - are you sure the server is running?')


def load_ollama_model(model_string: str, ollama_host: Union[str, List[str]], langchain_llm_kwargs={}):
    """
    Loads an Ollama LLM (Large Language Model) for a given model_string.

    Args:
        model_string (str): The model string in the format 'ollama/model_name'.
            For example, 'ollama/llama3:latest'.
        ollama_host (Union[str, List[str]]): The Ollama host(s) to use for loading the model.
        langchain_llm_kwargs (dict): Additional arguments passed to the LangChain constructor for the LLM.

    Returns:
        An instance of the LangChain Ollama client.

    Raises:
        ValueError: If the model_string is not valid or the server is unreachable.
    """

    ollama_host = ollama_host.rstrip('/')
    print(f'Connecting to Ollama host: {ollama_host}')
    return ChatOllama(base_url=ollama_host, model=model_string.split("/", maxsplit=1)[1], **langchain_llm_kwargs)