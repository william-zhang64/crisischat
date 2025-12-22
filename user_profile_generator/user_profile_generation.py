import argparse
import os
import sys
import glob
import logging
import copy
import datetime
import json
import numpy as np
import geopandas as gpd
import pandas as pd
# import pickle
import random
import re
import threading
import rasterio
from rasterio.features import shapes
import rasterio.plot
from shapely.geometry import shape, LineString, Polygon, MultiPolygon
import matplotlib.pyplot as plt
from collections import defaultdict
from typing import List, Tuple, Any

# Global directories
INDIVIDUAL_NEEDS_DIR = 'individual_needs_csvs_2023'
HOUSEHOLD_DFS_DIR = 'household_csvs_2023'
# TIME_DICTS_TEMP_DIR = 'time_dicts_temp'
# TIME_DICTS_DIR = 'time_dicts'
LOG_DIR = 'logs'

# Create required directories if they do not exist.
for directory in [INDIVIDUAL_NEEDS_DIR, HOUSEHOLD_DFS_DIR, LOG_DIR]:
    os.makedirs(directory, exist_ok=True)

def get_weights_region(water_depth_cells, population_cell):
    # Clip water depth cells to the population cell
    new_gdf = gpd.clip(water_depth_cells, population_cell)
    
    # Remove invalid geometries (e.g., LineString or None)
    mask_invalid = new_gdf['geometry'].apply(lambda x: not isinstance(x, (Polygon, MultiPolygon)))
    indices_to_remove = new_gdf[mask_invalid].index
    if not indices_to_remove.empty:
        logging.warning(f"Removing {len(indices_to_remove)} invalid geometries from clipped GeoDataFrame.")
    new_gdf.drop(index=indices_to_remove, inplace=True)
    
    # Calculate area weights for valid geometries
    indices = new_gdf.index
    area_weights = new_gdf.area / population_cell.area
    
    return list(indices), area_weights.values
  
def compute_demographic_dot_product(user_demo, coefficients):
    dot_product = 0.0
    for demo_group, group_coefs in coefficients.items():
        user_category = user_demo.get(demo_group)
        if user_category is not None:
            coef = group_coefs.get(user_category, 0)
            dot_product += coef
    return dot_product

def probability_need_help(individual_demographic, water_level, config):
    beta = config['beta']
    b = config['b']
    alpha_coefs = config['alpha']
    
    alpha_dot = compute_demographic_dot_product(individual_demographic, alpha_coefs)
    exponent = -beta * water_level - alpha_dot - b
    probability = 1.0 / (1.0 + np.exp(exponent))
    return probability
    
def probability_join_chatbot(individual_demographic, config):
    s = config['s']
    kappa_coefs = config['kappa']
    
    kappa_dot = compute_demographic_dot_product(individual_demographic, kappa_coefs)
    exponent = -kappa_dot - s
    probability = 1.0 / (1.0 + np.exp(exponent))
    return probability

def update_population_profile_gdf_for_households(row, frequency_cols_dict, fc_key, avg_weights):
    col_name = fc_key.replace("_categories", "")
    if row['population_profile_gdf'] is None or row['population_profile_gdf'].empty:
        logging.info(f"population_profile_gdf is empty for cell: {row['cell_id']}")
        return row['population_profile_gdf']

    weights = row[frequency_cols_dict[fc_key]['frequency_cols']].tolist()
    if sum(weights) == 0:
        logging.info(f"Using average weights for {fc_key} in cell {row['cell_id']}")
        weights = avg_weights

    household_ids = row['population_profile_gdf']['household_id'].unique()
    household_demographics = {}

    for household_id in household_ids:
        household_demographics[household_id] = random.choices(
            frequency_cols_dict[fc_key]['dem_cols'],  
            weights=weights,  
            k=1
        )[0]

    row['population_profile_gdf'][col_name] = row['population_profile_gdf']['household_id'].map(household_demographics)
    return row['population_profile_gdf']

def raster_to_gdf(raster_path, nodata_replacement=0):
    with rasterio.open(raster_path) as src:
        raster_data = src.read(1)
        raster_data = np.where(raster_data == src.nodata, nodata_replacement, raster_data)
        raster_data[np.isnan(raster_data)] = 0
        shapes_and_values = shapes(raster_data, transform=src.transform)
        gdf_rows = []
        for geom, value in shapes_and_values:
            shapely_geom = shape(geom)
            gdf_rows.append({"geometry": shapely_geom, "water_depth": value})
        gdf = gpd.GeoDataFrame(gdf_rows, crs=src.crs, geometry='geometry')
    return gdf

def counts_to_frequency(gdf, dem_cols, name):
    frequency_cols = []
    gdf[f'{name}_dem_sum'] = np.ceil(gdf[dem_cols].sum(axis=1)).astype(int)
    for dem_col in dem_cols:
        col_frequency = f'{dem_col}_frequency'
        gdf[col_frequency] = gdf[dem_col] / gdf[f'{name}_dem_sum']
        frequency_cols.append(col_frequency)
    return gdf, frequency_cols, f'{name}_dem_sum'

def create_population_profile_gdf(row, dem_frequency_cols_dict, avg_weights):
    weights = row[dem_frequency_cols_dict['frequency_cols']]
    if sum(weights) == 0:
        weights = avg_weights
    return random.choices(
        dem_frequency_cols_dict['dem_cols'],  
        weights=weights,                      
        k=row['total_count']                  
    )

def assign_household_ids(row, household_categories):
    population_profile_gdf = row['population_profile_gdf']

    if population_profile_gdf.empty:
        return population_profile_gdf

    household_sizes = []
    household_id = 1

    for category, size in household_categories.items():
        num_households = int(row[category])
        for _ in range(num_households):
            household_sizes.append((household_id, size))
            household_id += 1

    population_profile_gdf['household_id'] = np.nan
    population_profile_gdf['individual_id'] = np.nan

    idx = 0
    for household_id_val, size in household_sizes:
        population_profile_gdf.loc[idx:idx + size - 1, 'household_id'] = household_id_val
        population_profile_gdf.loc[idx:idx + size - 1, 'individual_id'] = range(1, size + 1)
        idx += size

    nan_indices = population_profile_gdf[population_profile_gdf['household_id'].isna()].index
    for i, nan_idx in enumerate(nan_indices):
        household_id += 1
        population_profile_gdf.at[nan_idx, 'household_id'] = household_id
        population_profile_gdf.at[nan_idx, 'individual_id'] = 1
        
    return population_profile_gdf

def update_population_profile_gdf(row, frequency_cols_dict, fc_key, avg_weights):
    col_name = fc_key.replace("_categories", "")
    if row['population_profile_gdf'] is None or row['population_profile_gdf'].empty:
        row['population_profile_gdf'] = gpd.GeoDataFrame()
    
    row['population_profile_gdf'][col_name] = create_population_profile_gdf(
        row, frequency_cols_dict[fc_key], avg_weights
    )
    return row['population_profile_gdf']

def process_chunk(input_dictionary):
    filtered_gdf_chunk, forecast_data_full_paths, functional_form, thread_id, my_task_id = input_dictionary
    individual_need_df = pd.DataFrame()
    time_dict = {}
    p_use_calculated = {}
    household_locations_dict = {}

    for file in forecast_data_full_paths:
        logging.info(f'File {file}')
        household_df = gpd.GeoDataFrame()
        water_gdf = raster_to_gdf(file)
        time_hour = extract_hour(file)
        logging.info(f'Thread {thread_id}: time_hour {time_hour}')
        intersection_gdf = gpd.sjoin(
            water_gdf,
            filtered_gdf_chunk[['cell_id', 'geometry']],
            how="inner",
            predicate="intersects"
        )
        logging.info(f'Thread {thread_id}: Unique cell count {len(intersection_gdf["cell_id"].unique())}')
        
        logging.info(f'intersection_gdf {intersection_gdf}')
        count = filtered_gdf_chunk['population_profile_gdf'].apply(lambda nested_df: nested_df.shape[0])
        logging.info(f'Thread {thread_id}: Population count {sum(count)}')
        for cellid in intersection_gdf['cell_id'].unique():    
            water_depths_for_cell_id = intersection_gdf[intersection_gdf['cell_id'] == cellid]
            population_in_cell = filtered_gdf_chunk['population_profile_gdf'][filtered_gdf_chunk['cell_id'] == cellid]
            households_cell_dict = defaultdict(list)

            for ir_index, individual_row in population_in_cell.values[0].iterrows():
                if individual_row['household_id'] not in households_cell_dict['household_id']:
                    if time_hour == 1:
                        indices, area_weights = get_weights_region(
                            water_depths_for_cell_id, 
                            filtered_gdf_chunk[filtered_gdf_chunk['cell_id'] == cellid]['geometry'].values[0]
                        )
                        choice = random.choices(indices, weights=area_weights, k=1)[0]
                        water_depth_cell_row = intersection_gdf[(intersection_gdf.index == choice) & (intersection_gdf.cell_id == cellid)].iloc[0]
                        water_depth = water_depth_cell_row['water_depth']
                        households_cell_dict['household_id'].append(individual_row['household_id'])
                        households_cell_dict['cell_id'].append(cellid)
                        households_cell_dict['point_x'].append(water_depth_cell_row['geometry'].centroid.x)
                        households_cell_dict['point_y'].append(water_depth_cell_row['geometry'].centroid.y)
                        households_cell_dict['water_depth'].append(water_depth)
                        households_cell_dict["time"].append(time_hour)
                        household_locations_dict[individual_row['household_id']] = water_depth_cell_row['geometry'].centroid
                    else:
                        location = household_locations_dict[individual_row['household_id']]
                        mask = intersection_gdf["geometry"].contains(location)
                        resulting_polygons = intersection_gdf[mask]
                        selected_polygon = resulting_polygons.iloc[0] if not resulting_polygons.empty else None
                        water_depth = selected_polygon['water_depth']
                        households_cell_dict['household_id'].append(individual_row['household_id'])  
                        households_cell_dict['cell_id'].append(cellid)  
                        households_cell_dict['geometry'].append(selected_polygon)
                        households_cell_dict['water_depth'].append(water_depth)
                        households_cell_dict["time"].append(time_hour)
                else:
                    water_depth = households_cell_dict['water_depth'][households_cell_dict['household_id'].index(individual_row['household_id'])]
    
                individual_record = individual_row.to_dict()
                p_help_individual = probability_need_help(individual_record, water_depth, functional_form)
                
                key = f"{cellid}, {individual_record['household_id']}, {individual_record['individual_id']}"
                if key not in p_use_calculated.keys():
                    p_use_individual = probability_join_chatbot(individual_record, functional_form)
                    p_use_calculated[key] = p_use_individual
                    individual_record['p_use_individual'] = p_use_individual
                else:
                    individual_record['p_use_individual'] = p_use_calculated[key]
                
                individual_record['p_help_individual'] = p_help_individual
                individual_record['cell_id'] = cellid
                individual_record['water_depth'] = water_depth
                individual_record['time'] = time_hour
                    
                individual_need_df = pd.concat([individual_need_df, pd.DataFrame([individual_record])], ignore_index=True)
            
            individual_need_df.to_csv(os.path.join(INDIVIDUAL_NEEDS_DIR, f'individual_need_df_{my_task_id}_{thread_id}.csv'))
            household_df = pd.concat([household_df, pd.DataFrame(households_cell_dict)], ignore_index=True)
        
        household_df.to_csv(os.path.join(HOUSEHOLD_DFS_DIR, f'household_df_{my_task_id}_{thread_id}_{time_hour}.csv'))
        # time_dict[time_hour] = {'household_df': household_df, 'individual_need_df': individual_need_df}
        # time_dict_file_path = os.path.join(TIME_DICTS_TEMP_DIR, f'time_dict_{my_task_id}_{thread_id}_{time_hour}.pkl')
        # try:
        #     with open(time_dict_file_path, 'wb') as file:
        #         pickle.dump(time_dict, file)
        #     logging.info(f"Thread {thread_id}: Object successfully pickled and saved to {time_dict_file_path}")
        # except IOError as e:
        #     logging.error(f"Thread {thread_id}: Error saving file: {e}")
            
    # time_dict_file_path = os.path.join(TIME_DICTS_DIR, f'time_dict_{my_task_id}_{thread_id}.pkl')
    # try:
    #     with open(time_dict_file_path, 'wb') as file:
    #         pickle.dump(time_dict, file)
    #     logging.info(f"Thread {thread_id}: Object successfully pickled and saved to {time_dict_file_path}")
    # except IOError as e:
    #     logging.error(f"Thread {thread_id}: Error saving file: {e}")

def extract_hour(filename):
    match = re.search(r'h_(\d+)', filename)
    if match:
        return int(match.group(1))

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("taskid")
    return parser.parse_args()
    
    
if __name__ == "__main__":
    args = parse_args()
    my_task_id = int(args.taskid)
    
    
    # Configure logging to write to a file with time stamps and log levels.
    LOG_FILE = os.path.join(LOG_DIR, f'app_{my_task_id}.log')
    logging.basicConfig(
        filename=LOG_FILE,
        filemode='a',
        format='%(asctime)s - %(levelname)s - %(message)s',
        level=logging.INFO
    )

    
    logging.info(f"Task id {my_task_id} beginning")
    
    logging.info(f"Started -- {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    with open('scenario_config.json', 'r') as file:
        scenario_config = json.load(file)
    with open(scenario_config['llm_config_path'], 'r') as file:
        llm_config = json.load(file)
    with open(scenario_config['demographics_mappings_path'], 'r') as file:
        demographics_mapping = json.load(file)
    with open(scenario_config['function_form'], 'r') as file:
        functional_form = json.load(file)
    
    logging.info(f"Scenario Config: {scenario_config}")
    
    population_gdf = gpd.read_file(scenario_config['population_grid_folder']+f'{my_task_id}.gdb')
    
    frequency_cols_dict = {}
    for dem_col_sets in demographics_mapping.keys():
        pop_col = scenario_config['population_column']
        population_gdf, frequency_cols, sum_col = counts_to_frequency(population_gdf, demographics_mapping[dem_col_sets]['col_list'], dem_col_sets)
        frequency_cols_dict[dem_col_sets] = {
            'frequency_cols': frequency_cols,
            'dem_cols': demographics_mapping[dem_col_sets]['col_list'],
            'sum_col': sum_col
        }
    population_gdf = population_gdf.fillna(0)
    population_gdf = population_gdf.replace([np.inf, -np.inf], 0)
    
    population_gdf['population_profile_gdf'] = [pd.DataFrame() for _ in range(len(population_gdf))]
    
    population_gdf["total_count"] = population_gdf.apply(
        lambda row: np.ceil(row[scenario_config['population_columns']][row[scenario_config['population_columns']] >= 0]).sum(), axis=1
    )
    
    for fc_key in frequency_cols_dict.keys():
        if demographics_mapping[fc_key]['type'] == 'individual':
            logging.info(f"Processing individual-level demographic: {fc_key}")
            avg_weights = population_gdf[frequency_cols_dict[fc_key]['frequency_cols']].mean().tolist()        
            population_gdf['population_profile_gdf'] = population_gdf.apply(
                lambda row: update_population_profile_gdf(row, frequency_cols_dict, fc_key, avg_weights),
                axis=1
            )
            
    for extra_attribute, attribute_data in scenario_config["extra_attributes_individual"].items():
        dem_cols = list(attribute_data.keys())
        weights = list(attribute_data.values())
        logging.info(f"Processing extra individual attribute: {extra_attribute}")
        for index, row in population_gdf.iterrows():
            choices = random.choices(
                dem_cols,
                weights=weights,
                k=row['total_count']
            )
            # Ensure population_profile_gdf exists before assignment
            if not row['population_profile_gdf'].empty:
                population_gdf.at[index, 'population_profile_gdf'][extra_attribute] = choices

    population_gdf['population_profile_gdf'] = population_gdf.apply(
        lambda row: assign_household_ids(row, scenario_config['household_categories']),
        axis=1
    )

    for fc_key in frequency_cols_dict.keys():
        if demographics_mapping[fc_key]['type'] == 'household':
            logging.info(f"Processing household-level demographic: {fc_key}")
            avg_weights = population_gdf[frequency_cols_dict[fc_key]['frequency_cols']].mean().tolist()
            population_gdf['population_profile_gdf'] = population_gdf.apply(
                lambda row: update_population_profile_gdf_for_households(row, frequency_cols_dict, fc_key, avg_weights),
                axis=1
            )
    copy_population_gdf = copy.deepcopy(population_gdf)
    for extra_attribute, attribute_data in scenario_config["extra_attributes_household"].items():
        dem_cols = list(attribute_data.keys())
        weights = list(attribute_data.values())
        logging.info(f"Processing extra household-level attribute: {extra_attribute}")
        for index, row in population_gdf.iterrows():
            population_profile_gdf = row['population_profile_gdf']
            if population_profile_gdf is None or population_profile_gdf.empty:
                # logging.info(f"population_profile_gdf is empty for cell: {row['cell_id']}")
                continue
            household_ids = population_profile_gdf['household_id'].unique()
            household_attributes = {}
            for household_id in household_ids:
                chosen_attribute = random.choices(dem_cols, weights=weights, k=1)[0]
                household_attributes[household_id] = chosen_attribute
            population_gdf.at[index, 'population_profile_gdf'][extra_attribute] = population_profile_gdf['household_id'].map(household_attributes)
            
    mask = population_gdf['population_profile_gdf'].apply(lambda gdf: not gdf.empty)

    filtered_population_gdf = population_gdf[mask]
    
    logging.info(f"Original DataFrame rows: {len(population_gdf)}")
    logging.info(f"Filtered DataFrame rows: {len(filtered_population_gdf)}")

    file_names = os.listdir(scenario_config['forecast_data_path'])
    filtered_files = [file for file in file_names if not file.startswith("._") and "ipynb" not in file and "max_max" not in file]
    sorted_files = sorted(filtered_files, key=extract_hour)
    forecast_data_full_paths = [os.path.join(scenario_config['forecast_data_path'], file) for file in sorted_files]

    split_chunks = np.array_split(filtered_population_gdf, min(48, len(filtered_population_gdf)))
    chunks = []
    for i, chunk in enumerate(split_chunks):
        # If needed, make a copy of the chunk:
        chunk = chunk.copy()
        chunks.append((chunk, forecast_data_full_paths, functional_form, i, my_task_id))
        
    threads = []
    for i, chunk_data in enumerate(chunks):
        thread = threading.Thread(
            target=process_chunk,
            args=(chunk_data,),
            name=f"Thread-{i}"
        )
        threads.append(thread)
        thread.start()
        logging.info(f"Started thread {thread.name} -- {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    for thread in threads:
        thread.join()
    logging.info(f"All threads finished -- {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # combine_all_files()
    # logging.info(f"Finished -- {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    