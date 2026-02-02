import geopandas as gpd
import shapely 
import random
import json

def generate_user_location():
    """Generate a random user location within given bounds"""
    file_path = json.load(open("settings.json"))["data"]["population_path"]
    x_min, y_min, x_max, y_max = get_bounds(file_path)
    return (random.uniform(x_min, x_max), random.uniform(y_min, y_max))

def get_bounds(file_path):
    """Get the total bounds of a GeoDataFrame"""
    gdf = gpd.read_parquet(file_path)
    gdf = gdf.to_crs("EPSG:4326")
    total_bounds = shapely.total_bounds(gdf.union_all())
    return [float(coord) for coord in total_bounds]  # x_min, y_min, x_max, y_max

