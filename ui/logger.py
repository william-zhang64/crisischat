import logging
from pathlib import Path

def setup_logging(log_file):
    # Create the logs folder
    file_path = Path(log_file)
    parent_dir = file_path.parent
    parent_dir.mkdir(parents=True, exist_ok=True)
    print(f"Directory {parent_dir} created if necessary")

    # Create a custom logger
    logger = logging.getLogger()
    logger.setLevel(logging.DEBUG)

    # Remove Gradio logger handlers if they exist
    for h in logger.handlers[:]:
        logger.removeHandler(h)

    # Create handlers
    c_handler = logging.StreamHandler()
    f_handler = logging.FileHandler(log_file)
    c_handler.setLevel(logging.INFO)
    f_handler.setLevel(logging.DEBUG)

    # Create formatters and add them to handlers
    c_format = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    f_format = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    c_handler.setFormatter(c_format)
    f_handler.setFormatter(f_format)

    # Add handlers to the logger
    logger.addHandler(c_handler)
    logger.addHandler(f_handler)

    for name in ("gradio", "uvicorn", "uvicorn.error", "uvicorn.access"):
        logging.getLogger(name).propogate = True
