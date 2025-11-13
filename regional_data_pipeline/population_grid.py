import rasterio
import geopandas as gpd
from shapely.geometry import shape, Polygon
from tqdm import tqdm
from pathlib import Path
import argparse
import logging
import matplotlib.pyplot as plt
import pyproj
import fiona

# Config setting so polyogns show up
pyproj.network.set_network_enabled(False)

logs_folder = Path('logs')
logs_folder.mkdir(exist_ok=True) 

logging.basicConfig(
    filename='logs/population_grid.log',  
    level=logging.INFO,  #
    format='%(asctime)s - %(levelname)s - %(message)s',
    filemode='a' 
)


def flood_raster_to_square_polygons(raster_path, save_file=True):
    """
    Convert raster cells to square polygons and save as a vector file.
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

        # print(rows, cols)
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
    gdf = gpd.GeoDataFrame({'cell_id': cell_ids, 'raster_row': row_vals, 'raster_col': col_vals, 'value': values, 'geometry': polygons}, crs=src.crs)
    gdf['value'] = gdf['value'].fillna(0)
    # Save to a vector file
    if save_file:
        raster_shapefile_path = f"{raster_path.parent / raster_path.stem}.shp"
        gdf.to_file(raster_shapefile_path, driver="ESRI Shapefile")
    return gdf

def create_population_grid(flood_gdf, gdb_path, layer_names, save_file=True):
    """
    Intersects flood raster with population grid and calculates population per cell.

    Args:
        flood_gdf (GeoDataFrame): GeoDataFrame of flood raster polygons.
        gdb_path (str): Path to database
        layer_names (list): List of GDB Census layers
        save_file (bool): Whether to save the output GeoDataFrame.

    Returns:
        GeoDataFrame: GeoDataFrame with population data per cell and GEOID column.
    """
    dfs = []
    for index, layer_name in enumerate(layer_names):
        # print(f"Processing layer: {index, layer_name}")
        # Read the current layer into a GeoDataFrame
        census_gdf = gpd.read_file(gdb_path, layer=index)
        flood_gdf = flood_gdf.to_crs(census_gdf.crs)
        intersections = gpd.overlay(flood_gdf, census_gdf, how="intersection")
        intersections = intersections.to_crs(flood_gdf.crs)
        intersections['overlap_area'] = intersections.geometry.area
        poly_area_map = census_gdf.set_index("GEOID")["geometry"].area
        intersections["poly_area"] = intersections["GEOID"].map(poly_area_map)
        intersections['fraction'] = intersections['overlap_area'] / intersections['poly_area']
    
        # Process all attributes dynamically
        BLOCK_COLS = ['STATEFP', 'COUNTYFP', 'TRACTCE', 'BLKGRPCE', 'GEOID', 'GEOIDFQ',
           'NAMELSAD', 'MTFCC', 'FUNCSTAT', 'ALAND', 'AWATER', 'INTPTLAT',
           'INTPTLON', 'geometry', "GEO_ID", "NAME"]
        TRACT_COLS = ['STATEFP', 'COUNTYFP', 'TRACTCE', 'GEOID', 'GEOIDFQ', 'NAME_x',
           'NAMELSAD', 'MTFCC', 'FUNCSTAT', 'ALAND', 'AWATER', 'INTPTLAT',
           'INTPTLON', 'GEO_ID', 'NAME_y', 'state', 'county', 'tract','geometry']
        attribute_columns = []
        if index == 0: 
            attribute_columns = [col for col in census_gdf.columns if col not in BLOCK_COLS]
        else:
            attribute_columns = [col for col in census_gdf.columns if col not in TRACT_COLS]
        # print(attribute_columns)
        for attr in attribute_columns:
            attr_map = census_gdf.set_index("GEOID")[attr]
            intersections[f"poly_{attr}"] = intersections["GEOID"].map(attr_map)
            intersections[f"cell_{attr}"] = intersections['fraction'] * intersections[f"poly_{attr}"]
    
        # Aggregate contributions for each cell
        cell_attributes = {}
        for attr in attribute_columns:
            cell_attributes[attr] = intersections.groupby('cell_id')[f"cell_{attr}"].sum().reset_index()
    
        # Merge aggregated attributes into flood_gdf
        cells_with_attributes = flood_gdf.copy()
        for attr, attr_df in cell_attributes.items():
            cells_with_attributes = cells_with_attributes.merge(attr_df, on='cell_id', how='left')
            cells_with_attributes[f"cell_{attr}"] = cells_with_attributes[f"cell_{attr}"].fillna(0)
    
        def make_contrib_dict(df):
            return dict(zip(df['GEOID'].astype(str), df['cell_Total_Population']))
        
        cell_contribs = (
            intersections.groupby('cell_id')
            .apply(make_contrib_dict)
            .reset_index(name="poly_contributions")
        )
        cells_with_attributes = cells_with_attributes.merge(cell_contribs, on="cell_id", how="left")
    
        # Ensure CRS consistency
        cells_with_attributes = cells_with_attributes.to_crs(flood_gdf.crs)

        dfs.append(cells_with_attributes)
    # print(len(dfs))
    combined_df = dfs[0].merge(
        dfs[1],
        on=["cell_id", "raster_row", "raster_col", "value", "geometry"],
        suffixes=("_bg", "_ct")
    )
    # Save the output files if requested
    if save_file:
        combined_df.to_file("shapefiles/population_grid.shp")
        combined_df.to_csv("csv/population_grid.csv")
    return combined_df

def plot_pop_grid(df, col):
    df.plot(
        column=col, 
        legend=True,
        figsize=(50, 50),
    )
    
    plt.savefig(f"plots/broward_{col}.png")


def main(args):
    # Paths
    raster_path = Path(args.raster_path)
    census_path = Path(args.census_path)
    
    # Convert raster to square polygons
    flood_gdf = flood_raster_to_square_polygons(raster_path)

    layer_names = fiona.listlayers(census_path)


    grid = create_population_grid(flood_gdf, census_path, layer_names)
    plot_pop_grid(grid, 'cell_Total_Population_bg')
    for age_col in ['cell_Age_Under_5','cell_Age_5_to_17', 'cell_Age_18_to_29' , 'cell_Age_30_to_39' , 'cell_Age_40_to_49' ,'cell_Age_50_to_64','cell_Age_65_and_over']: #perhaps should normalize with norm colors
        plot_pop_grid(grid, age_col)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Script to calculate percentage of census tract/block group cover on flood raster.')
    parser.add_argument('--raster_path', type=str, default='figs_2023/resampled/h_1_multi.tif')
    parser.add_argument('--census_path', type=str, default='geodb.gdb')
    args = parser.parse_args()
    main(args)