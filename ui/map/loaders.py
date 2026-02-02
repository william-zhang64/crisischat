from functools import lru_cache
import geopandas as gpd
import json
@lru_cache(maxsize=16)
def load_gdf(layer_name):
    settings = json.load(open("settings.json"))["data"]
    if layer_name == "population":
        return gpd.read_parquet(settings["population_path"])
    elif layer_name == "flood":
        return gpd.read_parquet(settings["flood_path"])
    elif layer_name == "shelters":
        return gpd.read_parquet(settings["shelters_path"])
    elif layer_name == "demand":
        return gpd.read_parquet(settings["demand_category_path"])