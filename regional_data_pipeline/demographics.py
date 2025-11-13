import argparse
import csv
import json
import logging
import os
from dataclasses import dataclass
from functools import reduce
from pathlib import Path
from zipfile import ZipFile
import geopandas as gpd
import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv
from tqdm import tqdm

logs_folder = Path("logs")
logs_folder.mkdir(exist_ok=True) 

logging.basicConfig(
    filename="logs/demographics.log",  
    level=logging.INFO,  #
    format="%(asctime)s - %(levelname)s - %(message)s",
    filemode="a" 
)
        
class DemographicsData:
    def __init__(self, 
                 config_path,
                 mappings_config_path):
        self.tables = []
        self.geodata = {}
        if config_path:
            self.config = self.load_config(config_path)
            self.config_path = config_path
            api_config = self.load_config(self.config['census_api_key_path'])
            self.api_key = api_config['api_key']
        if mappings_config_path:
            self.mappings = self.load_config(mappings_config_path)
            self.mappings_config_path = mappings_config_path

    def load_config(self, path):
        """
        Load configuration from a JSON file and 

        Args:
            config_path (str): Path to the configuration file (JSON).

        Returns:
            Config: An instance of the Config class with loaded properties.
        """
        try:
            with open(path, "r") as file:
                data = json.load(file)
                logging.info("JSON data loaded successfully:")
                return data
        except FileNotFoundError:
            logging.info(f"Error: {path} not found.")
        except json.JSONDecodeError:
            logging.info(f"Error: Invalid JSON format in {path}.")

    def save_config(self, new_data, path):
        try:
            with open(path, "w") as file:
                json.dump(new_data, file, indent=4)
            logging.info(f"Data successfully written to {path}.")
        except IOError:
            logging.info(f"Error: Could not write to {path}.")
            
    def run_pipeline(self):
        """Runs demographics pipeline"""
        steps = [
            (self.verify_output_folders, "Verifying output folders"),
            (self.download_demographics_data, "Downloading CSV data"),
            (self.process_demographics_data, "Processing demographics data"),
            (self.download_shapefiles, "Downloading shapefiles"),
            (self.unzip_data, "Unzipping data"),
            (self.join_data, "Joining census and shapefile data")
        ]
        
        with tqdm(total=len(steps), desc="Running workflow steps") as pbar:
            for step, label in steps:
                pbar.set_description(label)
                step()
                pbar.update(1)
            pbar.set_description("Workflow complete")
            
    def verify_output_folders(self):
        """Verifies that output folders exist"""
        Path(self.config["shapefile_output_dir"]).mkdir(parents=True, exist_ok=True)
        Path(self.config["census_output_dir"]).mkdir(parents=True, exist_ok=True)
    
    def download_demographics_data(self):    
        """Downloads demographic data from the Census Bureau API"""

        def clean_response(response, table_key, saved_tables):
            """ Cleans Census API response and puts it into table format"""
            data = response.json()
            df = pd.DataFrame(data[1:], columns=data[0])
            
            # Identify non-standard columns
            non_std_cols = [col for col in df.columns if col not in std_cols]
        
            # If non-standard columns contain non-NaN values
            if df is not None and not df[non_std_cols].isnull().all().all():
                # Rename columns
                column_mapping = dict(zip(metadata["Variable Name"], metadata["Label (Cleaned)"]))
                df.rename(columns=column_mapping, inplace=True)
                
                # Replace empty strings with NaN and drop columns
                df.replace("", np.nan, inplace=True)
                df.dropna(axis=1, how="all", inplace=True)
                
                self.tables.append(df)
                if self.config["save_tables"]:
                    df.to_csv(file_path, index=False)
                    # print(str(file_path))
                    if ((self.config["tables"][table_key]["both_res"]) and ('tract' not in str(file_path))) or (self.config["tables"][table_key]["both_res"]==False):
                        self.config["tables"][table_key]["file_path"] = str(file_path)
                        saved_tables.add(table_key)
                logging.info(f"File saved: {file_path}")
                return df, saved_tables
            else:
                logging.info(f"{resolution}: {table_attr["name"]} contains no data.")
                return None, saved_tables

        std_cols = ["GEO_ID", "NAME", "state", "county"] + list(self.config["resolutions"].keys())
    
        data_base_url = f"https://api.census.gov/data/{self.config["year"]}/acs/acs{self.config["survey_length"]}"
        metadata_url = f"https://api.census.gov/data/{self.config["year"]}/acs/acs{self.config["survey_length"]}/variables.json"

        # Initialize a set to track tables that have been successfully saved
        saved_tables = set()
        
        for table_key, table_attr in self.config["tables"].items():
    
            # Get table metadata
            metadata = self.download_and_filter_metadata(metadata_url, table_key, table_attr["name"])

            # Try various resolutions
            for resolution in self.config["resolutions"].keys():
                if table_key in saved_tables and not table_attr["both_res"]:
                    logging.info(f"Table {table_key} has already been saved. Skipping further resolutions.")
                    continue
                child_folder = Path(self.config["census_output_dir"]) / resolution
                child_folder.mkdir(parents=True, exist_ok=True)
        
                file_name = f"{table_key}_{table_attr["name"]}_State_{self.config["state"]}_{resolution}_{self.config["county"]}_{self.config["year"]}.csv"
                file_path = child_folder / file_name.replace(" ", "_")
                logging.info(f"This is file path: {self.config["tables"][table_key]["file_path"]}")
        
                # Skip download if file already exists
                if file_path.exists():
                    logging.info(f"File already exists: {file_path}. Skipping download.")
                    df = pd.read_csv(file_path)
                    self.tables.append(df)
                    # Mark the table as saved since the file exists
                    saved_tables.add(table_key)
                    break  # Exit loop since the table is already saved
                else:
                    # Query params for data download
                    query_params = {
                        "get": f"group({table_key})",
                        "for": f"{resolution}:*",
                        "in": f"state:{self.config["state"]} county:{self.config["county"]}",
                        "key": os.getenv("CENSUS_API_KEY")
                    }
                    response = requests.get(data_base_url, params=query_params)
                    if response.status_code == 200:
                        df, saved_tables = clean_response(response, table_key, saved_tables)
                        # Save the file
                        self.tables.append(df)
                        # Mark the table as saved since the file was successfully created                        
                    else:
                        logging.info(f"Error: {resolution} {table_attr["name"]} {response.status_code}")
        
        # Write updated configuration to JSON
        self.save_config(self.config, self.config_path)
        
    def download_and_filter_metadata(self, metadata_url, table_key, table_name):
        """Download metadata for a specific table and filter by a concept."""
        
        def clean_label(label):
            """Clean up labels by replacing "!!" with spaces and stripping whitespace."""
            return label.replace("!!", " ").strip()

        metadata_file_name = f"filtered_metadata_{table_key}_{table_name}.csv"
        metadata_file_path = Path(self.config["census_output_dir"]) / metadata_file_name
        if metadata_file_path.exists():
            logging.info(f"Metadata file already exists: {metadata_file_path}. Skipping download.")
            df = pd.read_csv(metadata_file_path)
            return df
        metadata_response = requests.get(metadata_url)
        if metadata_response.status_code == 200:
            metadata = metadata_response.json()
            variables = metadata.get("variables", {})
            filtered_data = []    
            for variable_name, details in variables.items():
                if table_key in variable_name:
                    filtered_data.append({
                        "Variable Name": variable_name,
                        "Label (Cleaned)": clean_label(details.get("label", "N/A")),
                        "Concept": details.get("concept", "N/A"),
                        "Predicate Type": details.get("predicateType", "N/A")
                    })
            df = pd.DataFrame(filtered_data)
            if self.config["save_metadata"]:
                df.to_csv(metadata_file_path, index=False)
                logging.info(f"Filtered metadata saved for table {table_key} ({table_name}) to {metadata_file_path}")
            return df
        else:
            logging.info(f"Error downloading metadata for table {table_key} ({table_name}): {metadata_response.status_code}")

    def calc_totals(self, geo_cols, age_path, household_path):
        cols = geo_cols + ["Estimate Total:"]
        age_df = pd.read_csv(age_path)[cols].rename(columns={"Estimate Total:": "Total_Population"})
        household_df = pd.read_csv(household_path)[cols].rename(columns={"Estimate Total:": "Total_Households"})
        joined_df = household_df.merge(age_df, on=geo_cols)
        return joined_df
        
    def process_data_wide(self, file_path, geo_cols, mapping, prefix):
        """
        Generalized function to process data in wide format.

        Args:
            file_path (str): Path to the CSV file.
            geo_cols (list): List of grouping variables to retain.
            mapping (dict): Dictionary mapping categories to substrings.
            prefix (str): Prefix for column names in the final dataframe.

        Returns:
            pd.DataFrame: Processed dataframe in wide format.
        """
        df = pd.read_csv(file_path)

        def recategorize(label):
            for category, substrings in mapping.items():
                if any(substring in label for substring in substrings):
                    return f"{prefix}_{category}"
            return None

        relevant_columns = [col for col in df.columns if col not in geo_cols]

        if prefix == "Transportation":
            df["Vehicle available"] = df["Estimate Total:"] - df["Estimate Total: No vehicle available"]
            relevant_columns.append("Vehicle available")

        recategorized_columns = [recategorize(col) for col in relevant_columns]
        df.rename(columns=dict(zip(relevant_columns, recategorized_columns)), inplace=True)

        for col in df.columns[df.columns.duplicated()].unique():
            df[col] = df.loc[:, col].sum(axis=1)
        df = df.loc[:, ~df.columns.duplicated()]

        df = df.drop(columns=[None], errors="ignore")
        return df

    
    def process_disability_data_wide(self, TRACT_COLS):
        """
        Processes disability-related data for census tracts in wide format.
        Args:
            TRACT_COLS (list): List of census tract columns(i.e geometry, GEOID) to retain.
        Returns:
            pd.DataFrame: Combined disability data in wide format.
        """
        disability_mapping = {
            "Hearing": (
                self.config["tables"]["B18102"]["file_path"],
                ["With a hearing difficulty"]
            ),
            "Vision": (
                self.config["tables"]["B18103"]["file_path"],
                ["With a vision difficulty"]
            ),
            "Cognitive": (
                self.config["tables"]["B18104"]["file_path"],
                ["With a cognitive difficulty"]
            ),
            "Ambulatory": (
                self.config["tables"]["B18105"]["file_path"],
                ["With an ambulatory difficulty"]
            ),
            "Self-Care": (
               self.config["tables"]["B18106"]["file_path"],
                ["With a self-care difficulty"]
            ),
            "Independent Living": (
                self.config["tables"]["B18107"]["file_path"],
                ["With an independent living difficulty"]
            )
        }


        processed_dfs = []

        for disability_type, (file_path, substrings) in disability_mapping.items():
            df = pd.read_csv(file_path)
            substring_cols = [col for col in df.columns if any(substring in col for substring in substrings)]
            df[f"Disability_{disability_type}"] = df[substring_cols].sum(axis=1)
            df = df[TRACT_COLS + [f"Disability_{disability_type}"]]
            processed_dfs.append(df)

        combined_df = pd.concat(processed_dfs, axis=1)
        combined_df = combined_df.loc[:, ~combined_df.columns.duplicated()]
        return combined_df

    
    def process_demographics_data(self):
        """
        Main function to process and combine data for block groups and census tracts in wide format.
        """
        TRACT_COLS = ["GEO_ID", "NAME", "state", "county", "tract"]
        BLOCK_COLS = ["GEO_ID", "NAME", "state", "county", "tract", "block group"]

        # Process census block group data
        age_block_group = self.process_data_wide(
            file_path=self.config["tables"]["B01001"]["file_path"],
            geo_cols=BLOCK_COLS,
            mapping= self.mappings["age"],
            prefix="Age"
        )
        income_block_group = self.process_data_wide(
            file_path=self.config["tables"]["B19001"]["file_path"],
            geo_cols=BLOCK_COLS,
            mapping= self.mappings["income"],
            prefix="Income"
        )
        household_block_group = self.process_data_wide(
            file_path=self.config["tables"]["B11016"]["file_path"],
            geo_cols=BLOCK_COLS,
            mapping= self.mappings["households"],
            prefix="Household"
        )
        # print(household_block_group.GEO_ID.dtype)

        total_block_group = self.calc_totals(BLOCK_COLS, self.config["tables"]["B01001"]["file_path"], self.config["tables"]["B11016"]["file_path"])
        # print(total_block_group)
        dfs = [age_block_group, income_block_group, household_block_group, total_block_group]
        block_group_combined = reduce(lambda left, right: pd.merge(left, right, on=BLOCK_COLS), dfs)
        block_group_combined = block_group_combined.loc[:, ~block_group_combined.columns.duplicated()]
        block_group_combined.to_csv(self.mappings["block_group_output_path"], index=False)

        # Process census tract data
        disability_census_tract = self.process_disability_data_wide(TRACT_COLS)
        language_census_tract = self.process_data_wide(
            file_path= self.config["tables"]["B16002"]["file_path"],
            geo_cols=TRACT_COLS,
            mapping=self.mappings["language"],
            prefix="Language"
        )
        vehicle_census_tract = self.process_data_wide(
            file_path= self.config["tables"]["B08201"]["file_path"],
            geo_cols=TRACT_COLS,
            mapping=self.mappings["vehicles"],
            prefix="Transportation"
        )
        total_census_tract = self.calc_totals(TRACT_COLS, 'csv/tract/B01001_Sex_By_Age_State_12_tract_011_2023.csv', 'csv/tract/B11016_Household_Type_by_Household_Size_State_12_tract_011_2023.csv')
        dfs = [disability_census_tract, language_census_tract, vehicle_census_tract, total_census_tract]
        census_tract_combined = reduce(lambda left, right: pd.merge(left, right, on=TRACT_COLS), dfs)
        census_tract_combined.to_csv(self.mappings["census_tract_output_path"], index=False)

        
    def download_shapefiles(self):
        """Download relevant shapefiles"""
        for resolution in list(self.config["resolutions"].keys()):
            shapefile_base_url = f"https://www2.census.gov/geo/tiger/TIGER{self.config["year"]}/{self.config["resolutions"][resolution]}/"
            file_name = f"tl_{self.config["year"]}_{self.config["state"]}_{self.config["resolutions"][resolution].lower()}.zip"
            url = shapefile_base_url + file_name

            file_path = Path(self.config["shapefile_output_dir"]) / file_name
            if file_path.exists():
                logging.info(f"File already exists: {file_path}. Skipping download.")
                continue  
    
            response = requests.get(url)
            if response.status_code == 200:
                with open(file_path, "wb") as file:
                    file.write(response.content)
                logging.info(f"Downloaded {file_name}")
            else:
                logging.info(f"Failed to download {file_name}")
            logging.info("Download completed.")

  
    def unzip_data(self):
        """Unzip shapefiles"""
        for zip_file_path in Path(self.config["shapefile_output_dir"]).rglob("tl*.zip"):
            extraction_path = zip_file_path.parent / zip_file_path.stem
            zip_file_mtime = zip_file_path.stat().st_mtime  
            if extraction_path.exists():
                extraction_path_mtime = extraction_path.stat().st_mtime  
                if zip_file_mtime <= extraction_path_mtime:
                    logging.info(f"Skipping extraction for {zip_file_path.name} (unchanged since last extraction).")
                    continue 
            logging.info(f"Extracting: {zip_file_path}")
            try:
                with ZipFile(zip_file_path, "r") as zip_ref:
                    logging.info(f"Extracting to: {extraction_path}")
                    zip_ref.extractall(extraction_path)
                logging.info(f"Successfully extracted {zip_file_path.name} to {extraction_path}")
            except Exception as e:
                logging.info(f"Error extracting {zip_file_path.name}: {e}")

    
    def join_data(self):
        """Join metadata to shapefile"""
        for shapefile in Path(self.config["shapefile_output_dir"]).rglob("tl*.shp"):
            col_ignore_list = ["NAME", "state", "county", "tract", "Estimate Total:"]
            gdf = gpd.read_file(shapefile)
            gdf = gdf[gdf["COUNTYFP"] == self.config["county"]]
            if "bg" in shapefile.stem:
                df = pd.read_csv("csv/block_group_combined.csv")
            elif "tract" in shapefile.stem:
                df = pd.read_csv("csv/census_tract_combined.csv")
            merged_df = pd.merge(gdf, df, left_on="GEOIDFQ", right_on="GEO_ID", how="left")
            if self.config["save_shapefiles"]:
                output_file_path = Path(self.config["shapefile_output_dir"]) / f"combined_{str(shapefile.stem)}.shp"
                merged_df.to_file("geodb.gdb", driver="OpenFileGDB", layer=str(shapefile.stem), layer_options={"TARGET_ARCGIS_VERSION":"ARCGIS_PRO_3_2_OR_LATER"})
        return self.geodata

    
def main(args):
    load_dotenv()
    data = DemographicsData(config_path=args.config, mappings_config_path=args.mapping_config)
    data.run_pipeline()
    

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Script to download Census demographic data, join it to shapefile and process raster.")
    parser.add_argument("--config", type=str, default="config.json", help="Configuration JSON file path")
    parser.add_argument("--mapping-config", type=str, default="mappings.json", help="Configuration JSON file path")

    args = parser.parse_args()
    main(args)
    



