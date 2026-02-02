import geopandas as gpd
import pandas as pd
from shapely.geometry import Polygon, Point
import rasterio
from pathlib import Path
import logging
logger = logging.getLogger(__name__)


def flood_raster_to_square_polygons(raster_path, column_name, save_file=False):
    """
    Convert raster cells to square polygons and return a GeoDataFrame.

    Parameters:
        raster_path (str): Path to the raster file.
        column_name (str): Name of the column for raster values.
        save_file (bool): Whether to save the resulting shapefile.

    Returns:
        gpd.GeoDataFrame: GeoDataFrame with raster values and geometries.
    """
    # Open the raster file
    with rasterio.open(raster_path) as src:
        # Read the raster data
        raster = src.read(1)  # Read the first band
        transform = src.transform  # Get the affine transform

        # Get raster dimensions
        rows, cols = raster.shape

        # Initialize lists for polygons and values
        polygons = []
        values = []
        row_vals = []
        col_vals = []
        cell_ids = []

        # Loop over each cell in the raster
        for row in range(rows):
            for col in range(cols):
                # Get the raster value for the current cell
                value = raster[row, col]

                # Calculate the coordinates of the cell's corners
                x_min, y_max = transform * (col, row)  # Top-left corner
                x_max, y_min = transform * (col + 1, row + 1)  # Bottom-right corner

                # Create a square polygon for the cell
                polygon = Polygon([
                    (x_min, y_max),  # Top-left
                    (x_max, y_max),  # Top-right
                    (x_max, y_min),  # Bottom-right
                    (x_min, y_min),  # Bottom-left
                    (x_min, y_max)   # Close the polygon
                ])

                # Append the polygon and its value
                polygons.append(polygon)
                values.append(value)
                row_vals.append(row)
                col_vals.append(col)
                cell_ids.append(int(f"{row}{col}"))

    # Create a GeoDataFrame
    gdf = gpd.GeoDataFrame(
        {'cell_id': cell_ids, 'raster_row': row_vals, 'raster_col': col_vals, column_name: values, 'geometry': polygons},
        crs=src.crs
    )
    gdf[column_name] = gdf[column_name].fillna(0)  # Replace NaN values with 0

    # Save to a vector file if requested
    if save_file:
        raster_shapefile_path = f"{raster_path.parent / raster_path.stem}.shp"
        gdf.to_file(raster_shapefile_path, driver="ESRI Shapefile")
        logger.info(f"Saved shapefile: {raster_shapefile_path}")

    return gdf

def combine_shapefiles(input_folder, output_file='../data/h_1000_combined.shp'):
    """
    Combine all shapefiles into one, with each column representing raster values from a different file.

    Parameters:
        input_folder (str): Path to the folder containing `.tif` files.
        output_file (str): Path to the output shapefile.

    Returns:
        gpd.GeoDataFrame: Combined GeoDataFrame.
    """
    input_folder = Path(input_folder)
    combined_gdf = None  # Initialize the combined GeoDataFrame

    # Ensure the folder exists
    if not input_folder.exists():
        raise FileNotFoundError(f"Input folder does not exist: {input_folder}")
    import re
    def extract_numeric_part(filename):
        match = re.search(r'h_(\d+)', filename.stem)  # Extract the number after "h_"
        return int(match.group(1)) if match else float('inf')  # Default to infinity if no match

    tiff_files = sorted(input_folder.glob("*.tif"), key=extract_numeric_part)
    # Iterate through all `.tif` files in the folder
    for i, tiff_file in enumerate(tiff_files):
        column_name = f"h_{i + 1}"  # Create a unique column name for each raster
        logger.info(f"Processing {tiff_file} with column name {column_name}...")
        gdf = flood_raster_to_square_polygons(tiff_file, column_name, save_file=False)

        if combined_gdf is None:
            combined_gdf = gdf  # Initialize the combined GeoDataFrame
        else:
            combined_gdf = combined_gdf.merge(gdf[['geometry', column_name]], on='geometry', how='outer')
    combined_gdf.to_file(output_file, driver="ESRI Shapefile")
    logger.info(f"Saved combined shapefile: {output_file}")

    return combined_gdf

def process_tifs():
    """Funcntion to combine raster files into a single shapefile."""
    combine_shapefiles('../data/1000m_average', output_file='../data/h_1000_combined.shp')

def process_csv_lat_lon(csv_path="data/shelters.csv"):
    """Function to convert csv to lat lon shapefile"""
    df = pd.read_csv(csv_path)
    if not {'Latitude', 'Longitude'}.issubset(df.columns):
        raise ValueError("CSV file must contain 'latitude' and 'longitude' columns.")
    df['geometry'] = df.apply(lambda row: Point(row['Longitude'], row['Latitude']), axis=1)
    df = df.drop(columns=['Latitude, Longitude (More significant digits)'])
    df["Shelter Name"] = df["Shelter Name"].map(str.title)
    df = df.rename(columns={"Shelter Name": "Name","Latitude": "latitude", "Longitude": "longitude"})
    gdf = gpd.GeoDataFrame(df, geometry='geometry')
    gdf.set_crs(epsg=4326, inplace=True)
    gdf.to_file("data/shelters.shp")


def convert_to_parquet(input_path, output_path):
    """Convert a GeoJSON/shapefiles to Parquet format."""
    gdf = gpd.read_file(input_path)
    if gdf.crs is None:
        gdf.set_crs(epsg=4326, inplace=True)
    else:
        gdf = gdf.to_crs(epsg=4326)
    gdf.to_parquet(output_path)
    logger.info(f"Converted {input_path} to {output_path}")

def convert_files():
    input_paths = ["../data/output.geojson", 
                   "../data/demand_category.geojson",
                   "../data/shelters.shp",
                   "../data/h_1000_combined.shp"
                   ]
    output_paths = ["../data/population.parquet", 
                    "../data/demand_category.parquet",
                    "../data/shelters.parquet",
                    "../data/flood.parquet"]
    """Convert multiple GeoJSON files to Parquet format."""
    for input_path, output_path in zip(input_paths, output_paths):
        convert_to_parquet(input_path, output_path)
