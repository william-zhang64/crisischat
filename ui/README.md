## Instructions

### Run with Conda
1. Intall conda environment file from yml file and activate env
    ```
    conda env create -f environment_ui.yml
    conda activate crisischat
    ```
2. Run `python app.py`. To develop, run `gradio app.py`, which will automatically update changes when files are changed.

### Run with Docker
1. Run the following commands
    ```
    docker compose -f docker-compose.yml up -d --build
    ```

### Run with OpenAI Models
- If using OpenAI API key, create a `.env` file for the API key.
    ```
    OPEN_API_KEY="<Insert Open API key here>"
    ```
    Update the model key in `settings.json` to be the following:
    ```
    "model":{
        "base_url": "",
        "model_provider": "openai", 
        "model_name": "<Insert model name here>",
    }
    ```

### Template file @Maxmime
- function-template.py
    - Also see shelter_intermediate() function in graph.py and schemas.py may also be relevant

### Directory Structure
```
ui/
├── assets/
│   └── pngs/
├── data/
│   ├──  map_layers/
│   │   ├── population.parquet
│   │   ├── flood.parquet
│   │   ├── shelters.parquet
│   │   └── demand_cateogry.parquet
│   └── demographic_key.csv
├── docker/
│   ├── docker-compose.yml
│   └── dockerfile
├── map/
│   ├── preprocess.py
│   ├── loaders.py
│   └── render.py
├── screenshots/
├── app.py
├── styles.css
├── graph.py
├── schemas.py
├── rag.py
├── generator.py - temp file to generate user location
├── logger.py
├── settings.json
└── environment_ui.yml
```